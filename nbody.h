#ifndef NBODY_H
#define NBODY_H

#include <cuda_runtime.h>

struct Particle
{
    float3 pos;
    float3 vel;
    float mass;
    float radius;
    float r, g, b; // color
};

// CUDA wrapper to update particles
void updateParticles(Particle* d_particles, int N, float dt, float G, float speedScale);

#endif