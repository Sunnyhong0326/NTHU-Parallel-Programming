#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
// time : 239
#define BLOCK_SIZE 64
#define HBS 32
const int INF = (1 << 30) - 1;

int numV, numE;
int n;
int *Dist;

void input(char* infile);
void output(char *outFileName);
void block_FW();
int ceil(int a, int b);

__global__ void Phase1(int* deviceDist, int round, int pitchOffset);
__global__ void Phase2(int* deviceDist, int round, int pitchOffset);
__global__ void Phase3(int* deviceDist, int round, int pitchOffset);

int main(int argc, char* argv[]) {
    input(argv[1]);
    block_FW();
    output(argv[2]);
    return 0;
}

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

void block_FW()
{
    int *deviceDist;
    /*normal cuda malloc + cudaMemcpy*/
    cudaHostRegister(Dist, n*n*sizeof(int), cudaHostRegisterMapped);
    cudaMalloc((void**)&deviceDist, sizeof(int)*n*n);
    cudaMemcpy(deviceDist, Dist, sizeof(int)*n*n, cudaMemcpyHostToDevice);
    /*cudaMallocPitch + cudaMemcpy2D*/
    // size_t pitch;
    // cudaHostRegister(Dist, n*n*sizeof(int), cudaHostRegisterMapped);
    // cudaMallocPitch((void**)&deviceDist, &pitch, n*sizeof(int), n);
    // cudaMemcpy2D(deviceDist, pitch, Dist, n*sizeof(int), n*sizeof(int), n, cudaMemcpyHostToDevice);

    // printf("n: %d\n", n);
    // printf("pitch: %d\n", pitch);
    /*Calculate Grid size and Block size in kernel function*/
    int numThreads = BLOCK_SIZE / 2;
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
    // cudaMemcpy2D(Dist, n*sizeof(int), deviceDist, pitch, n*sizeof(int), n, cudaMemcpyDeviceToHost);
    cudaMemcpy(Dist, deviceDist, sizeof(int)*n*n, cudaMemcpyDeviceToHost);
    /*free pointer*/
    cudaFree(deviceDist);
}


__global__ void Phase1(int* deviceDist, int round, int pitchOffset)
{
    const int x = threadIdx.x;
    const int y = threadIdx.y;
    const int offset = round * BLOCK_SIZE;

    __shared__ int pivotDist[BLOCK_SIZE][BLOCK_SIZE];
    pivotDist[y][x] = deviceDist[offset*(pitchOffset+1) + y*pitchOffset + x];
    pivotDist[y + HBS][x] = deviceDist[offset*(pitchOffset+1) + (y+HBS)*pitchOffset + x];
    pivotDist[y][x + HBS] = deviceDist[offset*(pitchOffset+1) + y*pitchOffset + x + HBS];
    pivotDist[y + HBS][x + HBS] = deviceDist[offset*(pitchOffset+1) + (y+HBS)*pitchOffset + x + HBS];
    __syncthreads();
    
    #pragma unroll 32
    for(int i = 0 ; i < BLOCK_SIZE ; i++) {
        pivotDist[y][x] = pivotDist[y][x] < (pivotDist[y][i] + pivotDist[i][x]) ? pivotDist[y][x] : (pivotDist[y][i] + pivotDist[i][x]);
        pivotDist[y + HBS][x] = pivotDist[y + HBS][x] < (pivotDist[y + HBS][i] + pivotDist[i][x]) ? pivotDist[y + HBS][x] : (pivotDist[y + HBS][i] + pivotDist[i][x]);
        pivotDist[y][x + HBS] = pivotDist[y][x + HBS] < (pivotDist[y][i] + pivotDist[i][x + HBS]) ? pivotDist[y][x + HBS] : (pivotDist[y][i] + pivotDist[i][x + HBS]);
        pivotDist[y + HBS][x + HBS] = pivotDist[y + HBS][x + HBS] < (pivotDist[y + HBS][i] + pivotDist[i][x + HBS]) ? pivotDist[y + HBS][x + HBS] : (pivotDist[y + HBS][i] + pivotDist[i][x + HBS]);
        __syncthreads();
    }

    deviceDist[offset*(pitchOffset+1) + y*pitchOffset + x] = pivotDist[y][x];
    deviceDist[offset*(pitchOffset+1) + (y+HBS)*pitchOffset + x] = pivotDist[y + HBS][x];
    deviceDist[offset*(pitchOffset+1) + y*pitchOffset + x + HBS] = pivotDist[y][x + HBS];
    deviceDist[offset*(pitchOffset+1) + (y+HBS)*pitchOffset + x + HBS] = pivotDist[y + HBS][x + HBS];
}

__global__ void Phase2(int* deviceDist, int round, int pitchOffset)
{
    const int i = blockIdx.x;
    if(i == round)
        return;

    const int x = threadIdx.x;
    const int y = threadIdx.y;
    
    const int offset = round * BLOCK_SIZE;

    __shared__ int pivotDist[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ int rowDist[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ int colDist[BLOCK_SIZE][BLOCK_SIZE];
    
    // i = y + offset;
    // j = x + blockIdx.x * BLOCK_SIZE;
    rowDist[y][x] = deviceDist[round*BLOCK_SIZE*pitchOffset + i*BLOCK_SIZE + y*pitchOffset + x];
    rowDist[y + HBS][x] = deviceDist[round*BLOCK_SIZE*pitchOffset + i*BLOCK_SIZE + (y+HBS)*pitchOffset + x];
    rowDist[y][x + HBS] = deviceDist[round*BLOCK_SIZE*pitchOffset + i*BLOCK_SIZE + y*pitchOffset + x + HBS];
    rowDist[y + HBS][x + HBS] = deviceDist[round*BLOCK_SIZE*pitchOffset + i*BLOCK_SIZE + (y+HBS)*pitchOffset + x + HBS];

    
    // i = y + blockIdx.x * BLOCK_SIZE;
    // j = x + offset;
    colDist[y][x] = deviceDist[i*BLOCK_SIZE*pitchOffset + round*BLOCK_SIZE + y*pitchOffset + x];
    colDist[y + HBS][x] = deviceDist[i*BLOCK_SIZE*pitchOffset + round*BLOCK_SIZE + (y+HBS)*pitchOffset + x];
    colDist[y][x + HBS] = deviceDist[i*BLOCK_SIZE*pitchOffset + round*BLOCK_SIZE + y*pitchOffset + x + HBS];
    colDist[y + HBS][x + HBS] = deviceDist[i*BLOCK_SIZE*pitchOffset + round*BLOCK_SIZE + (y+HBS)*pitchOffset + x + HBS];
    
    pivotDist[y][x] = deviceDist[offset*(pitchOffset+1) + y*pitchOffset + x];
    pivotDist[y + HBS][x] = deviceDist[offset*(pitchOffset+1) + (y+HBS)*pitchOffset + x];
    pivotDist[y][x + HBS] = deviceDist[offset*(pitchOffset+1) + y*pitchOffset + x + HBS];
    pivotDist[y + HBS][x + HBS] = deviceDist[offset*(pitchOffset+1) + (y+HBS)*pitchOffset + x + HBS];
    __syncthreads();

    #pragma unroll 32
    for(int i = 0 ; i < BLOCK_SIZE ; i++){
        rowDist[y][x] = rowDist[y][x] < (pivotDist[y][i] + rowDist[i][x]) ? rowDist[y][x] : (pivotDist[y][i] + rowDist[i][x]);
        rowDist[y + HBS][x] = rowDist[y + HBS][x] < (pivotDist[y + HBS][i] + rowDist[i][x]) ? rowDist[y + HBS][x] : (pivotDist[y + HBS][i] + rowDist[i][x]);
        rowDist[y][x + HBS] = rowDist[y][x + HBS] < (pivotDist[y][i] + rowDist[i][x + HBS]) ? rowDist[y][x + HBS] : (pivotDist[y][i] + rowDist[i][x + HBS]);
        rowDist[y + HBS][x + HBS] = rowDist[y + HBS][x + HBS] < (pivotDist[y + HBS][i] + rowDist[i][x + HBS]) ? rowDist[y + HBS][x + HBS] : (pivotDist[y + HBS][i] + rowDist[i][x + HBS]);

        colDist[y][x] = colDist[y][x] < (colDist[y][i] + pivotDist[i][x]) ? colDist[y][x] : (colDist[y][i] + pivotDist[i][x]);
        colDist[y + HBS][x] = colDist[y + HBS][x] < (colDist[y + HBS][i] + pivotDist[i][x]) ? colDist[y + HBS][x] : (colDist[y + HBS][i] + pivotDist[i][x]);
        colDist[y][x + HBS] = colDist[y][x + HBS] < (colDist[y][i] + pivotDist[i][x + HBS]) ? colDist[y][x + HBS] : (colDist[y][i] + pivotDist[i][x + HBS]);
        colDist[y + HBS][x + HBS] = colDist[y + HBS][x + HBS] < (colDist[y + HBS][i] + pivotDist[i][x + HBS]) ? colDist[y + HBS][x + HBS] : (colDist[y + HBS][i] + pivotDist[i][x + HBS]);
    }
    deviceDist[round*BLOCK_SIZE*pitchOffset + i*BLOCK_SIZE + y*pitchOffset + x] = rowDist[y][x];
    deviceDist[round*BLOCK_SIZE*pitchOffset + i*BLOCK_SIZE + (y+HBS)*pitchOffset + x] = rowDist[y + HBS][x];
    deviceDist[round*BLOCK_SIZE*pitchOffset + i*BLOCK_SIZE + y*pitchOffset + x + HBS] = rowDist[y][x + HBS];
    deviceDist[round*BLOCK_SIZE*pitchOffset + i*BLOCK_SIZE + (y+HBS)*pitchOffset + x + HBS] = rowDist[y + HBS][x + HBS];

    deviceDist[i*BLOCK_SIZE*pitchOffset + round*BLOCK_SIZE + y*pitchOffset + x] = colDist[y][x];
    deviceDist[i*BLOCK_SIZE*pitchOffset + round*BLOCK_SIZE + (y+HBS)*pitchOffset + x] = colDist[y + HBS][x];
    deviceDist[i*BLOCK_SIZE*pitchOffset + round*BLOCK_SIZE + y*pitchOffset + x + HBS] = colDist[y][x + HBS];
    deviceDist[i*BLOCK_SIZE*pitchOffset + round*BLOCK_SIZE + (y+HBS)*pitchOffset + x + HBS] = colDist[y + HBS][x + HBS];

    // i = y + offset;
    // j = x + blockIdx.x * BLOCK_SIZE;
    
}

__global__ void Phase3(int* deviceDist, int round, int pitchOffset)
{
    const int i = blockIdx.y;
    const int j = blockIdx.x;
    if(j == round || i == round)
        return;

    const int x = threadIdx.x;
    const int y = threadIdx.y;
    
    // const int offset = round * BLOCK_SIZE;

    __shared__ int pivotRowDist[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ int pivotColDist[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ int otherDist[BLOCK_SIZE][BLOCK_SIZE];
    // int i = y + offset;
    // int j = x + blockIdx.x * BLOCK_SIZE; 
    pivotRowDist[y][x] = deviceDist[round * BLOCK_SIZE * pitchOffset + j * BLOCK_SIZE + y * pitchOffset + x];
    pivotRowDist[y + HBS][x] = deviceDist[round * BLOCK_SIZE * pitchOffset + j * BLOCK_SIZE + (y + HBS) * pitchOffset + x];
    pivotRowDist[y][x + HBS] = deviceDist[round * BLOCK_SIZE * pitchOffset + j * BLOCK_SIZE + y * pitchOffset + x + HBS];
    pivotRowDist[y + HBS][x + HBS] = deviceDist[round * BLOCK_SIZE * pitchOffset + j * BLOCK_SIZE + (y + HBS) * pitchOffset + x + HBS];

    
    // i = y + blockIdx.y * BLOCK_SIZE;
    // j = x + offset;
    pivotColDist[y][x] = deviceDist[i * BLOCK_SIZE * pitchOffset + round * BLOCK_SIZE + y * pitchOffset + x];
    pivotColDist[y + HBS][x] = deviceDist[i * BLOCK_SIZE * pitchOffset + round * BLOCK_SIZE + (y+HBS) * pitchOffset + x];
    pivotColDist[y][x + HBS] = deviceDist[i * BLOCK_SIZE * pitchOffset + round * BLOCK_SIZE + y * pitchOffset + x + HBS];
    pivotColDist[y + HBS][x + HBS] = deviceDist[i * BLOCK_SIZE * pitchOffset + round * BLOCK_SIZE + (y+HBS) * pitchOffset + x + HBS];
    
    // i = y + blockIdx.y * BLOCK_SIZE;
    // j = x + blockIdx.x * BLOCK_SIZE;
    otherDist[y][x] = deviceDist[i * BLOCK_SIZE * pitchOffset + j * BLOCK_SIZE + y*pitchOffset + x];
    otherDist[y + HBS][x] = deviceDist[i * BLOCK_SIZE * pitchOffset + j * BLOCK_SIZE + (y+HBS)*pitchOffset + x];
    otherDist[y][x + HBS] = deviceDist[i * BLOCK_SIZE * pitchOffset + j * BLOCK_SIZE + y*pitchOffset + x + HBS];
    otherDist[y + HBS][x + HBS] = deviceDist[i * BLOCK_SIZE * pitchOffset + j * BLOCK_SIZE + (y+HBS)*pitchOffset + x + HBS];
    __syncthreads();

    #pragma unroll 32
    for(int i = 0 ; i < BLOCK_SIZE ; i++){
        otherDist[y][x] = otherDist[y][x] < (pivotColDist[y][i] + pivotRowDist[i][x]) ? otherDist[y][x] : (pivotColDist[y][i] + pivotRowDist[i][x]);
        otherDist[y + HBS][x] = otherDist[y + HBS][x] < (pivotColDist[y + HBS][i] + pivotRowDist[i][x]) ? otherDist[y + HBS][x] : (pivotColDist[y + HBS][i] + pivotRowDist[i][x]);
        otherDist[y][x + HBS] = otherDist[y][x + HBS] < (pivotColDist[y][i] + pivotRowDist[i][x + HBS]) ? otherDist[y][x + HBS] : (pivotColDist[y][i] + pivotRowDist[i][x + HBS]);
        otherDist[y + HBS][x + HBS] = otherDist[y + HBS][x + HBS] < (pivotColDist[y + HBS][i] + pivotRowDist[i][x + HBS]) ? otherDist[y + HBS][x + HBS] : (pivotColDist[y + HBS][i] + pivotRowDist[i][x + HBS]);
    }

    deviceDist[i * BLOCK_SIZE * pitchOffset + j * BLOCK_SIZE + y*pitchOffset + x] = otherDist[y][x];
    deviceDist[i * BLOCK_SIZE * pitchOffset + j * BLOCK_SIZE + (y+HBS)*pitchOffset + x] = otherDist[y + HBS][x];
    deviceDist[i * BLOCK_SIZE * pitchOffset + j * BLOCK_SIZE + y*pitchOffset + x + HBS] = otherDist[y][x + HBS];
    deviceDist[i * BLOCK_SIZE * pitchOffset + j * BLOCK_SIZE + (y+HBS)*pitchOffset + x + HBS] = otherDist[y + HBS][x + HBS];
}


