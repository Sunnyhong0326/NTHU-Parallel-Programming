#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>
#include <omp.h>
#include <time.h>

#define BLOCK_SIZE 64
#define HBS 32
const int INF = (1 << 30) - 1;

int numV, numE;
int n;
int *Dist;

double timeDiff(struct timespec start, struct timespec end){
    // function used to measure time in nano resolution
    float output;
    float nano = 1000000000.0;
    if(end.tv_nsec < start.tv_nsec) output = ((end.tv_sec - start.tv_sec -1)+(nano+end.tv_nsec-start.tv_nsec)/nano);
    else output = ((end.tv_sec - start.tv_sec)+(end.tv_nsec-start.tv_nsec)/nano);
    return output;
}

void input(char* infile) {
    FILE* file = fopen(infile, "rb");
    fread(&numV, sizeof(int), 1, file);
    fread(&numE, sizeof(int), 1, file);
    printf("numV: %d\n", numV);
    printf("numE: %d\n", numE);
    n = numV;
    // printf("n: %d\n", n);
    if(numV % BLOCK_SIZE != 0)
        n = numV + (BLOCK_SIZE - numV % BLOCK_SIZE);

    // if((n / BLOCK_SIZE) % 2)
    // {
    //     n += BLOCK_SIZE;
    // }
        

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
    pivotDist[y + HBS][x] = deviceDist[(i + HBS) * pitchOffset + j];
    pivotDist[y][x + HBS] = deviceDist[i * pitchOffset + j + HBS];
    pivotDist[y + HBS][x + HBS] = deviceDist[(i + HBS )* pitchOffset + j + HBS];
    __syncthreads();

    #pragma unroll 32
    for(int i = 0 ; i < BLOCK_SIZE ; i++) {
        pivotDist[y][x] = min(pivotDist[y][x], pivotDist[y][i] + pivotDist[i][x]);
        pivotDist[y + HBS][x] = min(pivotDist[y + HBS][x], pivotDist[y + HBS][i] + pivotDist[i][x]);
        pivotDist[y][x + HBS] = min(pivotDist[y][x + HBS], pivotDist[y][i] + pivotDist[i][x + HBS]);
        pivotDist[y + HBS][x + HBS] = min(pivotDist[y + HBS][x + HBS], pivotDist[y + HBS][i] + pivotDist[i][x + HBS]);
        __syncthreads();
    }

    deviceDist[i * pitchOffset + j] = pivotDist[y][x];
    deviceDist[(i + HBS) * pitchOffset + j] = pivotDist[y + HBS][x];
    deviceDist[i * pitchOffset + j + HBS] = pivotDist[y][x + HBS];
    deviceDist[(i + HBS )* pitchOffset + j + HBS] = pivotDist[y + HBS][x + HBS];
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
    pivotDist[y + HBS][x] = deviceDist[(i + HBS) * pitchOffset + j];
    pivotDist[y][x + HBS] = deviceDist[i * pitchOffset + j + HBS];
    pivotDist[y + HBS][x + HBS] = deviceDist[(i + HBS) * pitchOffset + j + HBS];

    __shared__ int rowDist[BLOCK_SIZE][BLOCK_SIZE];
    i = y + round * BLOCK_SIZE;
    j = x + blockIdx.x * BLOCK_SIZE;
    rowDist[y][x] = deviceDist[i * pitchOffset + j];
    rowDist[y + HBS][x] = deviceDist[(i + HBS) * pitchOffset + j];
    rowDist[y][x + HBS] = deviceDist[i * pitchOffset + j + HBS];
    rowDist[y + HBS][x + HBS] = deviceDist[(i + HBS) * pitchOffset + j + HBS];

    __shared__ int colDist[BLOCK_SIZE][BLOCK_SIZE];
    i = y + blockIdx.x * BLOCK_SIZE;
    j = x + round * BLOCK_SIZE;
    colDist[y][x] = deviceDist[i * pitchOffset + j];
    colDist[y + HBS][x] = deviceDist[(i + HBS) * pitchOffset + j];
    colDist[y][x + HBS] = deviceDist[i * pitchOffset + j + HBS];
    colDist[y + HBS][x + HBS] = deviceDist[(i + HBS) * pitchOffset + j + HBS];

    __syncthreads();

    #pragma unroll 32
    for(int i = 0 ; i < BLOCK_SIZE ; i++){
        rowDist[y][x] = min(rowDist[y][x], pivotDist[y][i] + rowDist[i][x]);
        rowDist[y + HBS][x] = min(rowDist[y + HBS][x], pivotDist[y + HBS][i] + rowDist[i][x]);
        rowDist[y][x + HBS] = min(rowDist[y][x + HBS], pivotDist[y][i] + rowDist[i][x + HBS]);
        rowDist[y + HBS][x + HBS] = min(rowDist[y + HBS][x + HBS], pivotDist[y + HBS][i] + rowDist[i][x + HBS]);

        colDist[y][x] = min(colDist[y][x], colDist[y][i] + pivotDist[i][x]);
        colDist[y + HBS][x] = min(colDist[y + HBS][x], colDist[y + HBS][i] + pivotDist[i][x]);
        colDist[y][x + HBS] = min(colDist[y][x + HBS], colDist[y][i] + pivotDist[i][x + HBS]);
        colDist[y + HBS][x + HBS] = min(colDist[y + HBS][x + HBS], colDist[y + HBS][i] + pivotDist[i][x + HBS]);
    }
    
    deviceDist[i * pitchOffset + j] = colDist[y][x];
    deviceDist[(i + HBS) * pitchOffset + j] = colDist[y + HBS][x];
    deviceDist[i * pitchOffset + j + HBS] = colDist[y][x + HBS];
    deviceDist[(i + HBS) * pitchOffset + j + HBS] = colDist[y + HBS][x + HBS];

    i = y + round * BLOCK_SIZE;
    j = x + blockIdx.x * BLOCK_SIZE;
    deviceDist[i * pitchOffset + j] = rowDist[y][x];
    deviceDist[(i + HBS) * pitchOffset + j] = rowDist[y + HBS][x];
    deviceDist[i * pitchOffset + j + HBS] = rowDist[y][x + HBS];
    deviceDist[(i + HBS) * pitchOffset + j + HBS] = rowDist[y + HBS][x + HBS];

}

__global__ void Phase3(int* deviceDist, int round, int pitchOffset, int yOffset)
{
    if(blockIdx.x == round || blockIdx.y + yOffset == round)
        return;

    const int x = threadIdx.x;
    const int y = threadIdx.y;

    __shared__ int pivotRowDist[BLOCK_SIZE][BLOCK_SIZE];
    int i = y + round * BLOCK_SIZE;
    int j = x + blockIdx.x * BLOCK_SIZE; 
    pivotRowDist[y][x] = deviceDist[i * pitchOffset + j];
    pivotRowDist[y + HBS][x] = deviceDist[(i + HBS) * pitchOffset + j];
    pivotRowDist[y][x + HBS] = deviceDist[i * pitchOffset + j + HBS];
    pivotRowDist[y + HBS][x + HBS] = deviceDist[(i + HBS) * pitchOffset + j + HBS];

    __shared__ int pivotColDist[BLOCK_SIZE][BLOCK_SIZE];
    i = y + (blockIdx.y + yOffset) * BLOCK_SIZE;
    j = x + round * BLOCK_SIZE;
    pivotColDist[y][x] = deviceDist[i * pitchOffset + j];
    pivotColDist[y + HBS][x] = deviceDist[(i + HBS) * pitchOffset + j];
    pivotColDist[y][x + HBS] = deviceDist[i * pitchOffset + j + HBS];
    pivotColDist[y + HBS][x + HBS] = deviceDist[(i + HBS) * pitchOffset + j + HBS];
    __syncthreads();
    
    __shared__ int otherDist[BLOCK_SIZE][BLOCK_SIZE];
    i = y + (blockIdx.y + yOffset) * BLOCK_SIZE;
    j = x + blockIdx.x * BLOCK_SIZE;
    otherDist[y][x] = deviceDist[i * pitchOffset + j];
    otherDist[y + HBS][x] = deviceDist[(i + HBS) * pitchOffset + j];
    otherDist[y][x + HBS] = deviceDist[i * pitchOffset + j + HBS];
    otherDist[y + HBS][x + HBS] = deviceDist[(i + HBS) * pitchOffset + j + HBS];

    #pragma unroll 64
    for(int i = 0 ; i < BLOCK_SIZE ; i++){
        otherDist[y][x] = min(otherDist[y][x], pivotColDist[y][i] + pivotRowDist[i][x]);
        otherDist[y + HBS][x] = min(otherDist[y + HBS][x], pivotColDist[y + HBS][i] + pivotRowDist[i][x]);
        otherDist[y][x + HBS] = min(otherDist[y][x + HBS], pivotColDist[y][i] + pivotRowDist[i][x + HBS]);
        otherDist[y + HBS][x + HBS] = min(otherDist[y + HBS][x + HBS], pivotColDist[y + HBS][i] + pivotRowDist[i][x + HBS]);
    }

    deviceDist[i * pitchOffset + j] = otherDist[y][x];
    deviceDist[(i + HBS) * pitchOffset + j] = otherDist[y + HBS][x];
    deviceDist[i * pitchOffset + j + HBS] = otherDist[y][x + HBS];
    deviceDist[(i + HBS) * pitchOffset + j + HBS] = otherDist[y + HBS][x + HBS];
}

void block_FW()
{
    cudaHostRegister(Dist, n*n*sizeof(int), cudaHostRegisterMapped);
    
    /*Calculate Grid size and Block size in kernel function*/
    int numThreads = 32;
    int numBlocks = n / BLOCK_SIZE;
    // printf("numBlocks: %d\n", numBlocks);
    dim3 threadsPerBlock(numThreads, numThreads);
    dim3 blocksPerGrid2(numBlocks, 1);

    int numRounds = ceil(n, BLOCK_SIZE);

    #pragma omp parallel num_threads(2)
    {
        int threadId = omp_get_thread_num();
        int *deviceDist;
        // size_t pitch;

        cudaSetDevice(threadId);
        // cudaMallocPitch((void**)&deviceDist, &pitch, n*sizeof(int), n);
        cudaMalloc((void**)&deviceDist, n*n*sizeof(int));

        int halfNumBlocks = numBlocks / 2;
        int yOffset = (threadId == 0) ? 0 : halfNumBlocks;
        int numRowBlocks = (threadId == 0) ? halfNumBlocks : numBlocks - halfNumBlocks;
        int startOffset = yOffset * BLOCK_SIZE * n;
        // int startPitchOffset = yOffset * BLOCK_SIZE * pitch / sizeof(int);
        dim3 blocksPerGrid3(numBlocks, numRowBlocks);

        // cudaMemcpy2D(deviceDist + startPitchOffset, pitch, Dist + startOffset, n*sizeof(int), n*sizeof(int), numRowBlocks * BLOCK_SIZE, cudaMemcpyHostToDevice);
        cudaMemcpy(deviceDist + startOffset, Dist + startOffset, numRowBlocks * n * BLOCK_SIZE * sizeof(int), cudaMemcpyHostToDevice);
        for(int i = 0 ; i < numRounds ; i++){
            int offset = i * BLOCK_SIZE * n;
            // int pitchOffset = i * BLOCK_SIZE * pitch / sizeof(int);
            if(i >= yOffset && i < yOffset + numRowBlocks && i != 0){
                // cudaMemcpy2D(Dist + offset, n*sizeof(int), deviceDist + pitchOffset, pitch, n*sizeof(int), BLOCK_SIZE, cudaMemcpyDeviceToHost);
                cudaMemcpy(Dist + offset, deviceDist + offset, BLOCK_SIZE * n * sizeof(int), cudaMemcpyDeviceToHost);
            }
            
            #pragma omp barrier

            if(i < yOffset || i >= yOffset + numRowBlocks) {
                // cudaMemcpy2D(deviceDist + pitchOffset, pitch, Dist + offset, n*sizeof(int), n*sizeof(int), BLOCK_SIZE, cudaMemcpyHostToDevice);
                cudaMemcpy(deviceDist + offset, Dist + offset, BLOCK_SIZE * n * sizeof(int), cudaMemcpyHostToDevice);
            }

            Phase1<<<1, threadsPerBlock>>>(deviceDist, i, n);
            Phase2<<<blocksPerGrid2, threadsPerBlock>>>(deviceDist, i, n);
            Phase3<<<blocksPerGrid3, threadsPerBlock>>>(deviceDist, i, n, yOffset);
        }
        
        // cudaMemcpy2D(Dist + startOffset, n*sizeof(int), deviceDist + startPitchOffset, pitch, n*sizeof(int), numRowBlocks * BLOCK_SIZE, cudaMemcpyDeviceToHost);
        cudaMemcpy(Dist + startOffset, deviceDist + startOffset, numRowBlocks * BLOCK_SIZE * n * sizeof(int), cudaMemcpyDeviceToHost);
        cudaFree(deviceDist);
    }
}

int main(int argc, char* argv[]) {
    struct timespec start_io, end_io;
    double io_time;
    struct timespec start_total, end_total;
    double total_time;
    clock_gettime(CLOCK_MONOTONIC, &start_total);
    clock_gettime(CLOCK_MONOTONIC, &start_io);
    input(argv[1]);
    clock_gettime(CLOCK_MONOTONIC, &end_io);
    io_time = timeDiff(start_io, end_io);

    block_FW();

    clock_gettime(CLOCK_MONOTONIC, &start_io);
    output(argv[2]);
    clock_gettime(CLOCK_MONOTONIC, &end_io);
    io_time += timeDiff(start_io, end_io);
    
    clock_gettime(CLOCK_MONOTONIC, &end_total);
    total_time = timeDiff(start_total, end_total);
    printf("I/O time: %f sec\n", io_time);
    printf("Total time: %f\n", total_time);
    return 0;
}