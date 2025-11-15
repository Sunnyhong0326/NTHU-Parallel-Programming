/*cuda2d alignment + pin memory*/
#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>

#define BLOCK_SIZE 64
#define HBS 32
const int INF = (1 << 30) - 1;

int numV, numE;
int n;
int *Dist;

void input(char* infile) {
    FILE* file = fopen(infile, "rb");
    fread(&numV, sizeof(int), 1, file);
    fread(&numE, sizeof(int), 1, file);
    n = numV;
    if(numV % BLOCK_SIZE != 0)
        n = numV + (BLOCK_SIZE - numV % BLOCK_SIZE);

    Dist = (int*)malloc(sizeof(int)*n*n);

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i == j) {
                Dist[i*n+j] = 0;
            } else {
                Dist[i*n+j] = INF;
            }
        }
    }

    int pair[3];
    for (int i = 0; i < numE; ++i) {
        fread(pair, sizeof(int), 3, file);
        Dist[pair[0]*n+pair[1]] = pair[2];
    }
    fclose(file);
}

void output(char* outFileName) {
    FILE* outfile = fopen(outFileName, "w");
    for (int i = 0; i < numV; ++i) {
        for (int j = 0; j < numV; ++j) {
            if (Dist[i*n+j] >= INF) Dist[i*n+j] = INF;
        }
        fwrite(Dist+i*n, sizeof(int), numV, outfile);
    }
    fclose(outfile);
}

int ceil(int a, int b) { return (a + b - 1) / b; }

__global__ void Phase1(int* deviceDist, int round, int pitchOffset)
{
    const int x = threadIdx.x;
    const int y = threadIdx.y;

    const int offset = round * BLOCK_SIZE;
    int i = y + round * BLOCK_SIZE;
    int j = x + round * BLOCK_SIZE;

    for(int k = offset ; k < BLOCK_SIZE + offset ; k++) {
        deviceDist[i * pitchOffset + j] = min(deviceDist[i * pitchOffset + j], deviceDist[i * pitchOffset + k] + deviceDist[k * pitchOffset + j]);
        // deviceDist[(i + HBS) * pitchOffset + j] = min(deviceDist[(i + HBS) * pitchOffset + j], pivotDist[y + HBS][k] + pivotDist[k][x]);
        // deviceDist[i * pitchOffset + j + HBS] = min(deviceDist[i * pitchOffset + j + HBS], pivotDist[y][k] + pivotDist[k][x + HBS]);
        // deviceDist[(i + HBS )* pitchOffset + j + HBS] = min(deviceDist[(i + HBS )* pitchOffset + j + HBS], pivotDist[y + HBS][k] + pivotDist[k][x + HBS]);
        __syncthreads();
    }

}

__global__ void Phase2(int* deviceDist, int round, int pitchOffset)
{
    if(blockIdx.x == round)
        return;

    const int x = threadIdx.x;
    const int y = threadIdx.y;
    const int offset = round * BLOCK_SIZE;

    int i = y + offset;
    int j = x + offset; 

    int row_i = y + offset;
    int row_j = x + blockIdx.x * BLOCK_SIZE;

    int col_i = y + blockIdx.x * BLOCK_SIZE;
    int col_j = x + offset;

    for(int k = offset ; k < BLOCK_SIZE + offset ; k++){
        deviceDist[row_i * pitchOffset + row_j] = min(deviceDist[row_i * pitchOffset + row_j], deviceDist[i * pitchOffset + k] + deviceDist[k * pitchOffset + row_j]);
        deviceDist[col_i * pitchOffset + col_j] = min(deviceDist[col_i * pitchOffset + col_j], deviceDist[col_i * pitchOffset + k] + deviceDist[k * pitchOffset + j]);
    }
}

__global__ void Phase3(int* deviceDist, int round, int pitchOffset)
{
    if(blockIdx.x == round || blockIdx.y == round)
        return;

    const int x = threadIdx.x;
    const int y = threadIdx.y;
    const int offset = round * BLOCK_SIZE;

    int i = y + blockIdx.y * BLOCK_SIZE;
    int j = x + blockIdx.x * BLOCK_SIZE;

    int row_i = y + round * BLOCK_SIZE;
    int row_j = x + blockIdx.x * BLOCK_SIZE; 

    int col_i = y + blockIdx.y * BLOCK_SIZE;
    int col_j = x + round * BLOCK_SIZE;

    for(int k = offset ; k < BLOCK_SIZE + offset ; k++){
        deviceDist[i * pitchOffset + j] = min(deviceDist[i * pitchOffset + j], deviceDist[col_i * pitchOffset + k] + deviceDist[k * pitchOffset + row_j]);
    }
}

void block_FW()
{
    int *deviceDist;
    /*normal cuda malloc + cudaMemcpy*/
    // cudaMalloc((void**)&deviceDist, sizeof(int)*n*n);
    // cudaMemcpy(deviceDist, Dist, sizeof(int)*n*n, cudaMemcpyHostToDevice);
    /*cudaMallocPitch + cudaMemcpy2D*/
    size_t pitch;
    cudaHostRegister(Dist, n*n*sizeof(int), cudaHostRegisterMapped);
    cudaMallocPitch((void**)&deviceDist, &pitch, n*sizeof(int), n);
    cudaMemcpy2D(deviceDist, pitch, Dist, n*sizeof(int), n*sizeof(int), n, cudaMemcpyHostToDevice);

    // printf("n: %d\n", n);
    // printf("pitch: %d\n", pitch);
    /*Calculate Grid size and Block size in kernel function*/
    int numThreads = BLOCK_SIZE;
    int numBlocks = n / BLOCK_SIZE;
    dim3 threadsPerBlock(numThreads, numThreads);
    dim3 blocksPerGrid2(numBlocks, 1);
    dim3 blocksPerGrid3(numBlocks, numBlocks);
    
    int numRounds = ceil(n, BLOCK_SIZE);
    for(int i = 0 ; i < numRounds ; i++){
        Phase1<<<1, threadsPerBlock>>>(deviceDist, i, n);
        Phase2<<<blocksPerGrid2, threadsPerBlock>>>(deviceDist, i, n);
        Phase3<<<blocksPerGrid3, threadsPerBlock>>>(deviceDist, i, n);
    }
    /*Load result back to host memory*/
    // cudaMemcpy(Dist, deviceDist, sizeof(int)*n*n, cudaMemcpyDeviceToHost);
    cudaMemcpy2D(Dist, n*sizeof(int), deviceDist, pitch, n*sizeof(int), n, cudaMemcpyDeviceToHost);
    /*free pointer*/
    cudaFree(deviceDist);
}

int main(int argc, char* argv[]) {
    input(argv[1]);
    block_FW();
    output(argv[2]);
    return 0;
}