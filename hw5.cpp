//#include <__clang_hip_math.h>
//#include <__clang_hip_runtime_wrapper.h>
#define HIP_ENABLE_EXTRA_WARP_SYNC_TYPES
#include <hip/hip_runtime.h>
#include <omp.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>
//#include <atomic>

#define HIP_CHECK(expression)                  \
{                                              \
    const hipError_t status = expression;      \
    if(status != hipSuccess){                  \
        std::cerr << "HIP error "              \
                  << status << ": "            \
                  << hipGetErrorString(status) \
                  << " at " << __FILE__ << ":" \
                  << __LINE__ << std::endl;    \
        exit(1);                               \
    }                                          \
}
#define WARP_SIZE 64
#define BLOCK_SIZE 256

#define n_steps 200000
#define dt 60.0
#define eps 1e-3
#define G 6.674e-11
#define planet_radius 1e7
#define missile_speed 1e6

namespace param {
__host__ __device__ double gravity_device_mass(double m0, double t) {
    return m0 + 0.5 * m0 * fabs(sin(t / 6000.0));
}
__host__ __device__ double get_missile_cost(double t) { return 1e5 + 1e3 * t; }
}  // namespace param

// Global Host Data (Read-only during SIM)
int n = -1, planet, asteroid, first_dev = INT_MAX, dev_num;
std::vector<double> h_qx, h_qy, h_qz, h_vx, h_vy, h_vz, h_m;
std::vector<uint8_t> h_type_id;
std::vector<std::string> type;

// Constants
__constant__ double c_launch_x, c_launch_y, c_launch_z;
__constant__ int c_first_dev_const;

// Results container to aggregate from threads
struct SimResult {
    std::vector<uint8_t> collide;
    std::vector<int> hit_time;
    int collide_step_prob2 = INT_MAX;
};

// Device globals
__device__ int d_collide_step_global = INT_MAX;
__device__ double d_min_dist2_global = 1e300; 

// --- Kernels ---

template <bool ENABLE_MISSILE>
__global__ void accel_step(
    int n, int step, int sim_offset,
    const double* __restrict__ qx, const double* __restrict__ qy, const double* __restrict__ qz,
    const double* __restrict__ m,
    double* __restrict__ ax, double* __restrict__ ay, double* __restrict__ az,
    const unsigned char* __restrict__ type_id,
    int planet = -1,
    const uint8_t* __restrict__ collide = nullptr,
    int* __restrict__ hit_time = nullptr
){
    int k = blockIdx.y; // Local simulation index
    int global_sim_idx = sim_offset + k;
    int target = c_first_dev_const + global_sim_idx;

    if(ENABLE_MISSILE){
        if(collide[k]) return;
    }

    const double *qx_k = qx + k * n;
    const double *qy_k = qy + k * n;
    const double *qz_k = qz + k * n;

    double *ax_k = ax + k * n;
    double *ay_k = ay + k * n;
    double *az_k = az + k * n;

    int i = blockIdx.x;
    if (i >= n) return; 

    double l_qx = qx_k[i];
    double l_qy = qy_k[i];
    double l_qz = qz_k[i];

    double p_qx = (planet >= 0) ? qx_k[planet] : 0.0;
    double p_qy = (planet >= 0) ? qy_k[planet] : 0.0;
    double p_qz = (planet >= 0) ? qz_k[planet] : 0.0;

    double l_ax = 0.0, l_ay = 0.0, l_az = 0.0;
    
    for(int j = threadIdx.x; j < n; j += blockDim.x){
        if (i == j) continue;
        
        double mj_val = m[j]; 
        double mj = (type_id[j] == 1) ? param::gravity_device_mass(mj_val, step * dt) : mj_val;

        if(ENABLE_MISSILE){
            if(j == target){
                double missile_dist = step * 60.0 * 1e6;
                double dx_p = qx_k[j] - p_qx;
                double dy_p = qy_k[j] - p_qy;
                double dz_p = qz_k[j] - p_qz;
                double dist2 = dx_p*dx_p + dy_p*dy_p + dz_p*dz_p;
                
                if(missile_dist * missile_dist > dist2){
                    mj = 0;
                    atomicMin(&hit_time[k], step);
                }
            }
        }

        double dx = qx_k[j] - l_qx;
        double dy = qy_k[j] - l_qy;
        double dz = qz_k[j] - l_qz;
        double dist_inv = rnorm4d(dx, dy, dz, eps);
        double r_dist3 = dist_inv * dist_inv * dist_inv;
        
        l_ax += G * mj * dx * r_dist3;
        l_ay += G * mj * dy * r_dist3;
        l_az += G * mj * dz * r_dist3;
    }

    double w_ax = __reduce_add_sync(-1L, l_ax);
    double w_ay = __reduce_add_sync(-1L, l_ay);
    double w_az = __reduce_add_sync(-1L, l_az);
    
    __shared__ double s_ax[BLOCK_SIZE / WARP_SIZE];
    __shared__ double s_ay[BLOCK_SIZE / WARP_SIZE];
    __shared__ double s_az[BLOCK_SIZE / WARP_SIZE];

    int tid = threadIdx.x;
    int lane = tid % WARP_SIZE;
    int warp_id = tid / WARP_SIZE;

    if (lane == 0){
        s_ax[warp_id] = w_ax;
        s_ay[warp_id] = w_ay;
        s_az[warp_id] = w_az;
    }

    __syncthreads();

    if(tid == 0){
        double g_ax = 0, g_ay = 0, g_az = 0;
        #pragma unroll
        for(int w = 0; w < (BLOCK_SIZE / WARP_SIZE); w++){
            g_ax += s_ax[w];
            g_ay += s_ay[w];
            g_az += s_az[w];
        }
        ax_k[i] = g_ax;
        ay_k[i] = g_ay;
        az_k[i] = g_az;
    }
}

template <bool ENABLE_MISSILE>
__global__ void vq_step(
    int n,
    double* __restrict__ qx, double* __restrict__ qy, double* __restrict__ qz,
    double* __restrict__ vx, double* __restrict__ vy, double* __restrict__ vz,
    const double* __restrict__ ax, const double* __restrict__ ay, const double* __restrict__ az,
    const uint8_t* __restrict__ collide = nullptr
){
    int k = blockIdx.y;
    if(ENABLE_MISSILE && collide[k]) return;

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n){
        int idx = i + k * n;
        vx[idx] += ax[idx] * dt;
        vy[idx] += ay[idx] * dt;
        vz[idx] += az[idx] * dt;

        qx[idx] += vx[idx] * dt;
        qy[idx] += vy[idx] * dt;
        qz[idx] += vz[idx] * dt;
    }
}

__global__ void updateMinDist(
    double* __restrict__ qx, double* __restrict__ qy, double* __restrict__ qz,
    int planet, int asteroid
){
    double dx = qx[planet] - qx[asteroid];
    double dy = qy[planet] - qy[asteroid];
    double dz = qz[planet] - qz[asteroid];
    double d2 = dx*dx + dy*dy + dz*dz;
    
    // Single thread execution -> No atomic needed
    if(d2 < d_min_dist2_global) {
        d_min_dist2_global = d2;
    }
}

// FIX: Added 'target_sim_idx' argument to accept dev_num from host
__global__ void updateStatus(
    int num_sims, int n, int step, int sim_offset, int planet, int asteroid, int target_sim_idx,
    double* __restrict__ qx, double* __restrict__ qy, double* __restrict__ qz,
    uint8_t* __restrict__ collide
){
    int k = blockIdx.x * blockDim.x + threadIdx.x; // Local Sim ID
    if(k >= num_sims) return;
    if(collide[k]) return;

    int idx_p = k * n + planet;
    int idx_a = k * n + asteroid;
    
    double dx = qx[idx_p] - qx[idx_a];
    double dy = qy[idx_p] - qy[idx_a];
    double dz = qz[idx_p] - qz[idx_a];
    
    if (dx*dx + dy*dy + dz*dz < planet_radius * planet_radius){
        collide[k] = 1;
        // Check "No Missile" case (Global ID == dev_num)
        int global_id = sim_offset + k;
        // FIX: Compare against passed argument
        if(global_id == target_sim_idx) {
            atomicMin(&d_collide_step_global, step);
        }
    }
}

__global__ void initSims(
    int n, int num_sims,
    const double* __restrict__ src_qx, const double* __restrict__ src_qy, const double* __restrict__ src_qz,
    const double* __restrict__ src_vx, const double* __restrict__ src_vy, const double* __restrict__ src_vz,
    double* __restrict__ dst_qx, double* __restrict__ dst_qy, double* __restrict__ dst_qz,
    double* __restrict__ dst_vx, double* __restrict__ dst_vy, double* __restrict__ dst_vz
){
    int k = blockIdx.y; 
    int i = blockIdx.x * blockDim.x + threadIdx.x; 
    
    if (i < n && k < num_sims) {
        int dst_idx = k * n + i;
        dst_qx[dst_idx] = src_qx[i]; dst_qy[dst_idx] = src_qy[i]; dst_qz[dst_idx] = src_qz[i];
        dst_vx[dst_idx] = src_vx[i]; dst_vy[dst_idx] = src_vy[i]; dst_vz[dst_idx] = src_vz[i];
    }
}


void read_input(const char* filename) {
    std::ifstream fin(filename);
    if(!fin) { std::cerr << "File not found" << std::endl; exit(1); }
    fin >> n >> planet >> asteroid;
    h_qx.resize(n); h_qy.resize(n); h_qz.resize(n);
    h_vx.resize(n); h_vy.resize(n); h_vz.resize(n);
    h_m.resize(n); type.resize(n); h_type_id.resize(n);
    
    first_dev = INT_MAX;
    for (int i = 0; i < n; i++) {
        fin >> h_qx[i] >> h_qy[i] >> h_qz[i] >> h_vx[i] >> h_vy[i] >> h_vz[i] >> h_m[i] >> type[i];
        if (type[i] == "planet") h_type_id[i] = 0;
        else if(type[i] == "device"){
            h_type_id[i] = 1;
            first_dev = std::min(first_dev, i);
        }
        else if(type[i] == "asteroid") h_type_id[i] = 2;
        else h_type_id[i] = 3;
    }
    dev_num = n - first_dev;
    if (first_dev == INT_MAX) { first_dev = n; dev_num = 0; }
}

void write_output(const char* filename, double min_dist, int collide_step,
    int gravity_device_id, double missile_cost) {
    std::ofstream fout(filename);
    fout << std::scientific
         << std::setprecision(std::numeric_limits<double>::digits10 + 1) << min_dist
         << '\n'
         << collide_step << '\n'
         << gravity_device_id << ' ' << missile_cost << '\n';
}

// Problem 1: Run on master thread / GPU 0
void run_prob1(double &result_min_dist) {
    HIP_CHECK(hipSetDevice(0));
    
    double *d_qx, *d_qy, *d_qz, *d_vx, *d_vy, *d_vz, *d_m, *d_ax, *d_ay, *d_az;
    uint8_t *d_type_id;

    HIP_CHECK(hipMalloc(&d_qx, n * sizeof(double)));
    HIP_CHECK(hipMalloc(&d_qy, n * sizeof(double)));
    HIP_CHECK(hipMalloc(&d_qz, n * sizeof(double)));
    HIP_CHECK(hipMalloc(&d_vx, n * sizeof(double)));
    HIP_CHECK(hipMalloc(&d_vy, n * sizeof(double)));
    HIP_CHECK(hipMalloc(&d_vz, n * sizeof(double)));
    HIP_CHECK(hipMalloc(&d_ax, n * sizeof(double)));
    HIP_CHECK(hipMalloc(&d_ay, n * sizeof(double)));
    HIP_CHECK(hipMalloc(&d_az, n * sizeof(double)));
    HIP_CHECK(hipMalloc(&d_m, n * sizeof(double)));
    HIP_CHECK(hipMalloc(&d_type_id, n * sizeof(uint8_t)));

    HIP_CHECK(hipMemcpy(d_qx, h_qx.data(), n * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_qy, h_qy.data(), n * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_qz, h_qz.data(), n * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_vx, h_vx.data(), n * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_vy, h_vy.data(), n * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_vz, h_vz.data(), n * sizeof(double), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_type_id, h_type_id.data(), n * sizeof(uint8_t), hipMemcpyHostToDevice));

    std::vector<double> m_prob1 = h_m;
    for (int i = 0; i < n; i++) if (h_type_id[i] == 1) m_prob1[i] = 0;
    HIP_CHECK(hipMemcpy(d_m, m_prob1.data(), n * sizeof(double), hipMemcpyHostToDevice));

    double huge_val = 1e300;
    HIP_CHECK(hipMemcpyToSymbol(d_min_dist2_global, &huge_val, sizeof(double)));

    for (int step = 0; step <= n_steps; step++) {
        if (step > 0) {
            accel_step<false><<<n, BLOCK_SIZE>>>(
                n, step, 0, d_qx, d_qy, d_qz, d_m, d_ax, d_ay, d_az, d_type_id, -1
            );
            vq_step<false><<<(n + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(
                n, d_qx, d_qy, d_qz, d_vx, d_vy, d_vz, d_ax, d_ay, d_az
            );
            updateMinDist<<<1, 1>>>(d_qx, d_qy, d_qz, planet, asteroid);
        }
    }

    HIP_CHECK(hipMemcpyFromSymbol(&result_min_dist, d_min_dist2_global, sizeof(double)));
    result_min_dist = sqrt(result_min_dist);

    HIP_CHECK(hipFree(d_qx)); HIP_CHECK(hipFree(d_qy)); HIP_CHECK(hipFree(d_qz));
    HIP_CHECK(hipFree(d_vx)); HIP_CHECK(hipFree(d_vy)); HIP_CHECK(hipFree(d_vz));
    HIP_CHECK(hipFree(d_ax)); HIP_CHECK(hipFree(d_ay)); HIP_CHECK(hipFree(d_az));
    HIP_CHECK(hipFree(d_m)); HIP_CHECK(hipFree(d_type_id));
}

int main(int argc, char** argv) {
    if (argc != 3) return 1;

    read_input(argv[1]);

    int num_devices;
    HIP_CHECK(hipGetDeviceCount(&num_devices));
    if(num_devices == 0) { std::cerr << "No GPU found" << std::endl; exit(1); }

    // --- STRATEGY SELECTION ---
    // If N is small, the overhead of managing multiple GPUs (context creation, thread sync)
    // outweighs the compute benefit. We stick to 1 GPU for small cases.
    // Based on your judge data, N < 512 is faster on single GPU.
    bool use_multi_gpu = (n >= 512) && (num_devices > 1);
    
    // Explicitly set number of threads based on strategy
    int active_devices = use_multi_gpu ? num_devices : 1;
    omp_set_num_threads(active_devices);

    // --- Problem 1 ---
    double min_dist_val;
    run_prob1(min_dist_val);

    // --- Problem 2 & 3 ---
    int total_sims = dev_num + 1;
    
    // Store results per device/thread
    std::vector<SimResult> results(active_devices);

    #pragma omp parallel
    {
        // 1. Get Thread ID & Set Device
        int tid = omp_get_thread_num();
        
        // If single GPU mode, we stay on device 0. 
        // If multi-GPU, we map thread 0 -> GPU 0, thread 1 -> GPU 1, etc.
        int dev_id = tid; 
        HIP_CHECK(hipSetDevice(dev_id));

        // 2. Calculate Workload Chunk
        // If we are forcing single GPU, that single thread takes ALL sims.
        int sims_per_gpu = total_sims / active_devices;
        int remainder = total_sims % active_devices;
        
        // Distribute: Threads < remainder get +1 sim
        int my_count = sims_per_gpu + (tid < remainder ? 1 : 0);
        int my_offset = tid * sims_per_gpu + std::min(tid, remainder);

        if(my_count > 0){
            // 3. Allocate Local Resources
            double *d_qx, *d_qy, *d_qz, *d_vx, *d_vy, *d_vz;
            double *d_ax, *d_ay, *d_az, *d_m;
            uint8_t *d_collide, *d_type_id;
            int *d_hit_time;

            int N_total = n * my_count;
            
            HIP_CHECK(hipMalloc(&d_qx, N_total * sizeof(double)));
            HIP_CHECK(hipMalloc(&d_qy, N_total * sizeof(double)));
            HIP_CHECK(hipMalloc(&d_qz, N_total * sizeof(double)));
            HIP_CHECK(hipMalloc(&d_vx, N_total * sizeof(double)));
            HIP_CHECK(hipMalloc(&d_vy, N_total * sizeof(double)));
            HIP_CHECK(hipMalloc(&d_vz, N_total * sizeof(double)));
            HIP_CHECK(hipMalloc(&d_ax, N_total * sizeof(double)));
            HIP_CHECK(hipMalloc(&d_ay, N_total * sizeof(double)));
            HIP_CHECK(hipMalloc(&d_az, N_total * sizeof(double)));
            HIP_CHECK(hipMalloc(&d_m, n * sizeof(double)));
            HIP_CHECK(hipMalloc(&d_type_id, n * sizeof(uint8_t)));
            HIP_CHECK(hipMalloc(&d_collide, my_count * sizeof(uint8_t)));
            HIP_CHECK(hipMalloc(&d_hit_time, my_count * sizeof(int)));

            HIP_CHECK(hipMemcpyToSymbol(c_launch_x, &h_qx[planet], sizeof(double)));
            HIP_CHECK(hipMemcpyToSymbol(c_launch_y, &h_qy[planet], sizeof(double)));
            HIP_CHECK(hipMemcpyToSymbol(c_launch_z, &h_qz[planet], sizeof(double)));
            HIP_CHECK(hipMemcpyToSymbol(c_first_dev_const, &first_dev, sizeof(int)));

            double *d_init_qx, *d_init_qy, *d_init_qz, *d_init_vx, *d_init_vy, *d_init_vz;
            HIP_CHECK(hipMalloc(&d_init_qx, n * sizeof(double)));
            HIP_CHECK(hipMalloc(&d_init_qy, n * sizeof(double)));
            HIP_CHECK(hipMalloc(&d_init_qz, n * sizeof(double)));
            HIP_CHECK(hipMalloc(&d_init_vx, n * sizeof(double)));
            HIP_CHECK(hipMalloc(&d_init_vy, n * sizeof(double)));
            HIP_CHECK(hipMalloc(&d_init_vz, n * sizeof(double)));

            HIP_CHECK(hipMemcpy(d_init_qx, h_qx.data(), n * sizeof(double), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_init_qy, h_qy.data(), n * sizeof(double), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_init_qz, h_qz.data(), n * sizeof(double), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_init_vx, h_vx.data(), n * sizeof(double), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_init_vy, h_vy.data(), n * sizeof(double), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_init_vz, h_vz.data(), n * sizeof(double), hipMemcpyHostToDevice));
            
            HIP_CHECK(hipMemcpy(d_m, h_m.data(), n * sizeof(double), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_type_id, h_type_id.data(), n * sizeof(uint8_t), hipMemcpyHostToDevice));

            HIP_CHECK(hipMemset(d_ax, 0, N_total * sizeof(double)));
            HIP_CHECK(hipMemset(d_ay, 0, N_total * sizeof(double)));
            HIP_CHECK(hipMemset(d_az, 0, N_total * sizeof(double)));
            HIP_CHECK(hipMemset(d_collide, 0, my_count * sizeof(uint8_t)));
            HIP_CHECK(hipMemset(d_hit_time, 0x7f, my_count * sizeof(int)));

            int init_val = INT_MAX;
            HIP_CHECK(hipMemcpyToSymbol(d_collide_step_global, &init_val, sizeof(int)));

            initSims<<<dim3((n + BLOCK_SIZE - 1)/BLOCK_SIZE, my_count), BLOCK_SIZE>>>(
                n, my_count, d_init_qx, d_init_qy, d_init_qz, d_init_vx, d_init_vy, d_init_vz,
                d_qx, d_qy, d_qz, d_vx, d_vy, d_vz
            );
            HIP_CHECK(hipFree(d_init_qx)); HIP_CHECK(hipFree(d_init_qy)); HIP_CHECK(hipFree(d_init_qz));
            HIP_CHECK(hipFree(d_init_vx)); HIP_CHECK(hipFree(d_init_vy)); HIP_CHECK(hipFree(d_init_vz));

            for(int step = 0; step <= n_steps; step++){
                if(step > 0){
                    accel_step<true><<<dim3(n, my_count), BLOCK_SIZE>>>(
                        n, step, my_offset, 
                        d_qx, d_qy, d_qz, d_m, 
                        d_ax, d_ay, d_az, d_type_id, planet, 
                        d_collide, d_hit_time
                    );
                    vq_step<true><<<dim3((n + BLOCK_SIZE - 1) / BLOCK_SIZE, my_count), BLOCK_SIZE>>>(
                        n, d_qx, d_qy, d_qz, d_vx, d_vy, d_vz, 
                        d_ax, d_ay, d_az, d_collide
                    );
                }
                updateStatus<<<(my_count + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(
                    my_count, n, step, my_offset, planet, asteroid, dev_num,
                    d_qx, d_qy, d_qz, d_collide
                );
            }

            results[tid].collide.resize(my_count);
            results[tid].hit_time.resize(my_count);
            HIP_CHECK(hipMemcpy(results[tid].collide.data(), d_collide, my_count * sizeof(uint8_t), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(results[tid].hit_time.data(), d_hit_time, my_count * sizeof(int), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpyFromSymbol(&results[tid].collide_step_prob2, d_collide_step_global, sizeof(int)));

            HIP_CHECK(hipFree(d_qx)); HIP_CHECK(hipFree(d_qy)); HIP_CHECK(hipFree(d_qz));
            HIP_CHECK(hipFree(d_vx)); HIP_CHECK(hipFree(d_vy)); HIP_CHECK(hipFree(d_vz));
            HIP_CHECK(hipFree(d_ax)); HIP_CHECK(hipFree(d_ay)); HIP_CHECK(hipFree(d_az));
            HIP_CHECK(hipFree(d_m)); HIP_CHECK(hipFree(d_type_id));
            HIP_CHECK(hipFree(d_collide)); HIP_CHECK(hipFree(d_hit_time));
        }
    }

    // --- Aggregate Results ---
    int collide_step_final = INT_MAX;
    int min_missile_hit = INT_MAX;
    int gravity_device_id = -1;
    double missile_cost = 0;

    for(const auto& res : results){
        if(res.collide_step_prob2 < collide_step_final) collide_step_final = res.collide_step_prob2;
    }
    if (collide_step_final == INT_MAX) collide_step_final = -2;

    std::vector<uint8_t> all_collide;
    std::vector<int> all_hit_time;
    for(const auto& res : results){
        all_collide.insert(all_collide.end(), res.collide.begin(), res.collide.end());
        all_hit_time.insert(all_hit_time.end(), res.hit_time.begin(), res.hit_time.end());
    }

    bool always_destroy = true;
    for (int k = 0; k < dev_num; k++){
        if(all_collide[k] == 0){
            always_destroy = false;
            if(all_hit_time[k] < min_missile_hit){
                min_missile_hit = all_hit_time[k];
                missile_cost = param::get_missile_cost(all_hit_time[k] * dt);
                gravity_device_id = first_dev + k;
            }
        }
    }

    bool base_case_safe = (all_collide[dev_num] == 0);
    if(always_destroy && !base_case_safe) {
        missile_cost = 0; gravity_device_id = -1;
    } else if (base_case_safe) {
        missile_cost = 0; gravity_device_id = -1;
    }

    write_output(argv[2], min_dist_val, collide_step_final, gravity_device_id, missile_cost);

    return 0;
}