#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <GL/glu.h>
#include <vector>
#include <cstdlib>
#include <ctime>
#include <iostream>
#include "nbody.h"

// Simulation parameters
const int NUM_PARTICLES = 300;
const float dt = 0.01f;
const float G = 1.0f;
float speedFactor = 1.0f;

std::vector<Particle> particles;

float randFloat(){ return static_cast<float>(rand())/RAND_MAX; }

void initParticles() {
    particles.clear();
    for(int i=0;i<NUM_PARTICLES;i++){
        Particle p;
        p.pos = make_float3((randFloat()-0.5f)*20, (randFloat()-0.5f)*20, (randFloat()-0.5f)*20);
        p.vel = make_float3((randFloat()-0.5f)*0.2f, (randFloat()-0.5f)*0.2f, (randFloat()-0.5f)*0.2f);
        p.mass = 1.0f + randFloat()*10.0f;   // mass 1-11
        p.radius = 0.1f + 0.05f * p.mass;    // radius bigger and mass-scaled
        p.r = randFloat(); p.g = randFloat(); p.b = randFloat();
        particles.push_back(p);
    }
}

void renderParticles(){
    GLUquadric* quad = gluNewQuadric();
    for(auto& p : particles){
        glColor3f(p.r,p.g,p.b);
        glPushMatrix();
        glTranslatef(p.pos.x, p.pos.y, p.pos.z);
        gluSphere(quad, p.radius, 12, 12);
        glPopMatrix();
    }
    gluDeleteQuadric(quad);
}

void keyCallback(GLFWwindow* window, int key, int scancode, int action, int mods){
    if(action==GLFW_PRESS||action==GLFW_REPEAT){
        if(key==GLFW_KEY_UP) speedFactor*=1.2f;
        if(key==GLFW_KEY_DOWN) speedFactor*=0.8f;
    }
}

int main(){
    srand(time(0));
    initParticles();

    if(!glfwInit()) return -1;
    GLFWwindow* window = glfwCreateWindow(1024, 768, "CUDA N-Body", NULL, NULL);
    if(!window){ glfwTerminate(); return -1; }
    glfwMakeContextCurrent(window);
    glewInit();
    glfwSetKeyCallback(window,keyCallback);

    glEnable(GL_DEPTH_TEST);

    Particle* d_particles;
    cudaMalloc(&d_particles, NUM_PARTICLES*sizeof(Particle));
    cudaMemcpy(d_particles, particles.data(), NUM_PARTICLES*sizeof(Particle), cudaMemcpyHostToDevice);

    while(!glfwWindowShouldClose(window)){
        glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);
        glMatrixMode(GL_PROJECTION);
        glLoadIdentity();
        gluPerspective(60.0, 1024.0/768.0, 0.1, 100.0);
        glMatrixMode(GL_MODELVIEW);
        glLoadIdentity();
        gluLookAt(0,0,50, 0,0,0, 0,1,0);

        updateParticles(d_particles, NUM_PARTICLES, dt, G, speedFactor);
        cudaMemcpy(particles.data(), d_particles, NUM_PARTICLES*sizeof(Particle), cudaMemcpyDeviceToHost);

        renderParticles();
        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    cudaFree(d_particles);
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}