#include "nbody.h"
#include <cuda_runtime.h>

__global__ void nbodyKernel(Particle* p, int N, float dt, float G, float speedScale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= N) return;

    float3 pos_i = p[i].pos;
    float3 vel_i = p[i].vel;
    float mass_i = p[i].mass;

    float3 force = make_float3(0,0,0);

    for(int j=0;j<N;j++){
        if(j==i) continue;
        float3 r;
        r.x = p[j].pos.x - pos_i.x;
        r.y = p[j].pos.y - pos_i.y;
        r.z = p[j].pos.z - pos_i.z;
        float distSqr = r.x*r.x + r.y*r.y + r.z*r.z + 1e-2f;
        float invDist = rsqrtf(distSqr);
        float invDist3 = invDist*invDist*invDist;
        float f = G * mass_i * p[j].mass * invDist3;
        force.x += f*r.x;
        force.y += f*r.y;
        force.z += f*r.z;
    }

    vel_i.x += force.x/mass_i*dt*speedScale;
    vel_i.y += force.y/mass_i*dt*speedScale;
    vel_i.z += force.z/mass_i*dt*speedScale;

    pos_i.x += vel_i.x*dt*speedScale;
    pos_i.y += vel_i.y*dt*speedScale;
    pos_i.z += vel_i.z*dt*speedScale;

    p[i].pos = pos_i;
    p[i].vel = vel_i;
}

// CPU-callable wrapper
void updateParticles(Particle* d_particles, int N, float dt, float G, float speedScale) {
    dim3 threads(256);
    dim3 blocks((N + threads.x - 1)/threads.x);
    nbodyKernel<<<blocks, threads>>>(d_particles, N, dt, G, speedScale);
    cudaDeviceSynchronize();
}