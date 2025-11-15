/*use shared memory*/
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

    int i = y + round * BLOCK_SIZE;
    int j = x + round * BLOCK_SIZE;

    __shared__ int pivotDist[BLOCK_SIZE][BLOCK_SIZE];
    pivotDist[y][x] = deviceDist[i * pitchOffset + j];
    __syncthreads();

    #pragma unroll 32
    for(int i = 0 ; i < BLOCK_SIZE ; i++) {
        pivotDist[y][x] = min(pivotDist[y][x], pivotDist[y][i] + pivotDist[i][x]);
        __syncthreads();
    }

    deviceDist[i * pitchOffset + j] = pivotDist[y][x];
}

__global__ void Phase2(int* deviceDist, int round, int pitchOffset)
{
    if(blockIdx.x == round)
        return;

    const int x = threadIdx.x;
    const int y = threadIdx.y;

    __shared__ int pivotDist[BLOCK_SIZE][BLOCK_SIZE];
    int i = y + round * BLOCK_SIZE;
    int j = x + round * BLOCK_SIZE;
    pivotDist[y][x] = deviceDist[i * pitchOffset + j];

    __shared__ int rowDist[BLOCK_SIZE][BLOCK_SIZE];
    i = y + round * BLOCK_SIZE;
    j = x + blockIdx.x * BLOCK_SIZE;
    rowDist[y][x] = deviceDist[i * pitchOffset + j];

    __shared__ int colDist[BLOCK_SIZE][BLOCK_SIZE];
    i = y + blockIdx.x * BLOCK_SIZE;
    j = x + round * BLOCK_SIZE;
    colDist[y][x] = deviceDist[i * pitchOffset + j];

    __syncthreads();

    #pragma unroll 32
    for(int i = 0 ; i < BLOCK_SIZE ; i++){
        rowDist[y][x] = min(rowDist[y][x], pivotDist[y][i] + rowDist[i][x]);

        colDist[y][x] = min(colDist[y][x], colDist[y][i] + pivotDist[i][x]);
    }
    
    deviceDist[i * pitchOffset + j] = colDist[y][x];

    i = y + round * BLOCK_SIZE;
    j = x + blockIdx.x * BLOCK_SIZE;
    deviceDist[i * pitchOffset + j] = rowDist[y][x];

    
}

__global__ void Phase3(int* deviceDist, int round, int pitchOffset)
{
    if(blockIdx.x == round || blockIdx.y == round)
        return;

    const int x = threadIdx.x;
    const int y = threadIdx.y;

    __shared__ int pivotRowDist[BLOCK_SIZE][BLOCK_SIZE];
    int i = y + round * BLOCK_SIZE;
    int j = x + blockIdx.x * BLOCK_SIZE; 
    pivotRowDist[y][x] = deviceDist[i * pitchOffset + j];

    __shared__ int pivotColDist[BLOCK_SIZE][BLOCK_SIZE];
    i = y + blockIdx.y * BLOCK_SIZE;
    j = x + round * BLOCK_SIZE;
    pivotColDist[y][x] = deviceDist[i * pitchOffset + j];
    __syncthreads();
    
    __shared__ int otherDist[BLOCK_SIZE][BLOCK_SIZE];
    i = y + blockIdx.y * BLOCK_SIZE;
    j = x + blockIdx.x * BLOCK_SIZE;
    otherDist[y][x] = deviceDist[i * pitchOffset + j];
    otherDist[y + HBS][x] = deviceDist[(i + HBS) * pitchOffset + j];
    otherDist[y][x + HBS] = deviceDist[i * pitchOffset + j + HBS];
    otherDist[y + HBS][x + HBS] = deviceDist[(i + HBS) * pitchOffset + j + HBS];

    for(int i = 0 ; i < BLOCK_SIZE ; i++){
        otherDist[y][x] = min(otherDist[y][x], pivotColDist[y][i] + pivotRowDist[i][x]);
    }

    deviceDist[i * pitchOffset + j] = otherDist[y][x];
}

void block_FW()
{
    int *deviceDist;
    /*normal cuda malloc + cudaMemcpy*/
    // cudaMalloc((void**)&deviceDIST, sizeof(int)*n*n);
    // cudaMemcpy(deviceDIST, Dist, sizeof(int)*n*n, cudaMemcpyHostToDevice);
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
        Phase1<<<1, threadsPerBlock>>>(deviceDist, i, pitch / sizeof(int));
        Phase2<<<blocksPerGrid2, threadsPerBlock>>>(deviceDist, i, pitch / sizeof(int));
        Phase3<<<blocksPerGrid3, threadsPerBlock>>>(deviceDist, i, pitch / sizeof(int));
    }
    /*Load result back to host memory*/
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