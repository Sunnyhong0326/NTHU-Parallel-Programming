#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>
#include <time.h>
// time : 239-249
#define BLOCK_SIZE 64
#define HBS 32
const int INF = (1 << 30) - 1;

int numV, numE;
int n;
int *Dist;

#include <pthread.h>
#include <time.h>

typedef struct {
    FILE* outfile;
    int*  Dist;
    int   n;         // padded size
    int   numV;      // original vertex count
    int   numBlocks;
    int   blockSize;

    bool* ready;     // ready[rowBlock] == true when rows copied
    pthread_mutex_t* mutex;
    pthread_cond_t*  cond;
} WriterContext;

void* writer_thread_func(void* arg) {
    WriterContext* ctx = (WriterContext*)arg;

    for (int rowBlock = 0; rowBlock < ctx->numBlocks; ++rowBlock) {
        int rowStart = rowBlock * ctx->blockSize;
        if (rowStart >= ctx->numV) {
            // remaining rows are padding
            break;
        }

        // wait until this block-row is ready
        pthread_mutex_lock(ctx->mutex);
        while (!ctx->ready[rowBlock]) {
            pthread_cond_wait(ctx->cond, ctx->mutex);
        }
        pthread_mutex_unlock(ctx->mutex);

        int rowEnd = rowStart + ctx->blockSize;
        if (rowEnd > ctx->numV) rowEnd = ctx->numV;

        for (int i = rowStart; i < rowEnd; ++i) {
            int* row = ctx->Dist + i * ctx->n;
            // #pragma omp parallel for
            // for (int j = 0; j < ctx->numV; ++j) {
            //     if (row[j] >= INF) row[j] = INF;
            // }
            fwrite(row, sizeof(int), ctx->numV, ctx->outfile);
        }
    }

    return NULL;
}

double timeDiff(struct timespec start, struct timespec end) {
    double sec  = (double)(end.tv_sec  - start.tv_sec);
    double nsec = (double)(end.tv_nsec - start.tv_nsec) * 1e-9;
    return sec + nsec;
}

int ceil_int(int a, int b) { return (a + b - 1) / b; }

void input(char* infile) {
    FILE* file = fopen(infile, "rb");
    fread(&numV, sizeof(int), 1, file);
    fread(&numE, sizeof(int), 1, file);
    printf("numV: %d\n", numV);
    printf("numE: %d\n", numE);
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
    pivotRowDist[y + HBS][x] = deviceDist[(i + HBS) * pitchOffset + j];
    pivotRowDist[y][x + HBS] = deviceDist[i * pitchOffset + j + HBS];
    pivotRowDist[y + HBS][x + HBS] = deviceDist[(i + HBS) * pitchOffset + j + HBS];

    __shared__ int pivotColDist[BLOCK_SIZE][BLOCK_SIZE];
    i = y + blockIdx.y * BLOCK_SIZE;
    j = x + round * BLOCK_SIZE;
    pivotColDist[y][x] = deviceDist[i * pitchOffset + j];
    pivotColDist[y + HBS][x] = deviceDist[(i + HBS) * pitchOffset + j];
    pivotColDist[y][x + HBS] = deviceDist[i * pitchOffset + j + HBS];
    pivotColDist[y + HBS][x + HBS] = deviceDist[(i + HBS) * pitchOffset + j + HBS];
    __syncthreads();
    
    __shared__ int otherDist[BLOCK_SIZE][BLOCK_SIZE];
    i = y + blockIdx.y * BLOCK_SIZE;
    j = x + blockIdx.x * BLOCK_SIZE;
    otherDist[y][x] = deviceDist[i * pitchOffset + j];
    otherDist[y + HBS][x] = deviceDist[(i + HBS) * pitchOffset + j];
    otherDist[y][x + HBS] = deviceDist[i * pitchOffset + j + HBS];
    otherDist[y + HBS][x + HBS] = deviceDist[(i + HBS) * pitchOffset + j + HBS];

    #pragma unroll 32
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

__global__ void Phase3_row(int* deviceDist, int round, int pitchOffset, int rowBlock)
{
    int bx = blockIdx.x;
    int by = rowBlock;

    if (bx == round || by == round)
        return;

    const int x = threadIdx.x;
    const int y = threadIdx.y;

    __shared__ int pivotRowDist[BLOCK_SIZE][BLOCK_SIZE];
    int i = y + round * BLOCK_SIZE;
    int j = x + bx * BLOCK_SIZE; 
    pivotRowDist[y][x] = deviceDist[i * pitchOffset + j];
    pivotRowDist[y + HBS][x] = deviceDist[(i + HBS) * pitchOffset + j];
    pivotRowDist[y][x + HBS] = deviceDist[i * pitchOffset + j + HBS];
    pivotRowDist[y + HBS][x + HBS] = deviceDist[(i + HBS) * pitchOffset + j + HBS];

    __shared__ int pivotColDist[BLOCK_SIZE][BLOCK_SIZE];
    i = y + by * BLOCK_SIZE;
    j = x + round * BLOCK_SIZE;
    pivotColDist[y][x] = deviceDist[i * pitchOffset + j];
    pivotColDist[y + HBS][x] = deviceDist[(i + HBS) * pitchOffset + j];
    pivotColDist[y][x + HBS] = deviceDist[i * pitchOffset + j + HBS];
    pivotColDist[y + HBS][x + HBS] = deviceDist[(i + HBS) * pitchOffset + j + HBS];
    __syncthreads();
    
    __shared__ int otherDist[BLOCK_SIZE][BLOCK_SIZE];
    i = y + by * BLOCK_SIZE;
    j = x + bx * BLOCK_SIZE;
    otherDist[y][x] = deviceDist[i * pitchOffset + j];
    otherDist[y + HBS][x] = deviceDist[(i + HBS) * pitchOffset + j];
    otherDist[y][x + HBS] = deviceDist[i * pitchOffset + j + HBS];
    otherDist[y + HBS][x + HBS] = deviceDist[(i + HBS) * pitchOffset + j + HBS];

    #pragma unroll 32
    for(int k = 0 ; k < BLOCK_SIZE ; k++){
        otherDist[y][x] = min(otherDist[y][x], pivotColDist[y][k] + pivotRowDist[k][x]);
        otherDist[y + HBS][x] = min(otherDist[y + HBS][x], pivotColDist[y + HBS][k] + pivotRowDist[k][x]);
        otherDist[y][x + HBS] = min(otherDist[y][x + HBS], pivotColDist[y][k] + pivotRowDist[k][x + HBS]);
        otherDist[y + HBS][x + HBS] = min(otherDist[y + HBS][x + HBS], pivotColDist[y + HBS][k] + pivotRowDist[k][x + HBS]);
    }

    deviceDist[i * pitchOffset + j] = otherDist[y][x];
    deviceDist[(i + HBS) * pitchOffset + j] = otherDist[y + HBS][x];
    deviceDist[i * pitchOffset + j + HBS] = otherDist[y][x + HBS];
    deviceDist[(i + HBS) * pitchOffset + j + HBS] = otherDist[y + HBS][x + HBS];
}

void block_FW_streaming_write(const char* outFileName)
{
    int *deviceDist;
    size_t pitch;

    // Pin host Dist so async D2H is efficient
    cudaHostRegister(Dist, n * n * sizeof(int), cudaHostRegisterMapped);

    // Device alloc + initial copy
    cudaMallocPitch((void**)&deviceDist, &pitch, n * sizeof(int), n);
    cudaMemcpy2D(deviceDist, pitch,
                 Dist, n * sizeof(int),
                 n * sizeof(int), n,
                 cudaMemcpyHostToDevice);

    int numThreads = BLOCK_SIZE / 2;
    int numBlocks  = n / BLOCK_SIZE;
    dim3 threadsPerBlock(numThreads, numThreads);
    dim3 blocksPerGrid2(numBlocks, 1);
    dim3 blocksPerGrid3(numBlocks, numBlocks);

    int pitchOffset = pitch / sizeof(int);
    int numRounds   = ceil_int(n, BLOCK_SIZE);
    int lastRound   = numRounds - 1;

    // two streams: compute & copy
    cudaStream_t computeStream, copyStream;
    cudaStreamCreate(&computeStream);
    cudaStreamCreate(&copyStream);

    // ---------------- Rounds 0 .. lastRound-1: unchanged ----------------
    for (int r = 0; r < lastRound; ++r) {
        Phase1<<<1,              threadsPerBlock, 0, computeStream>>>(deviceDist, r, pitchOffset);
        Phase2<<<blocksPerGrid2, threadsPerBlock, 0, computeStream>>>(deviceDist, r, pitchOffset);
        Phase3<<<blocksPerGrid3, threadsPerBlock, 0, computeStream>>>(deviceDist, r, pitchOffset);
    }

    // ---------------- Last round: overlap Phase3_row + D2H + write ----------------
    int r = lastRound;
    Phase1<<<1,              threadsPerBlock, 0, computeStream>>>(deviceDist, r, pitchOffset);
    Phase2<<<blocksPerGrid2, threadsPerBlock, 0, computeStream>>>(deviceDist, r, pitchOffset);

    // events to mark D2H completion per block-row
    cudaEvent_t* copyEvents = (cudaEvent_t*)malloc(numBlocks * sizeof(cudaEvent_t));
    for (int i = 0; i < numBlocks; ++i) {
        cudaEventCreate(&copyEvents[i]);
    }

    // ready flags for writer
    bool* ready = (bool*)calloc(numBlocks, sizeof(bool));
    pthread_mutex_t mtx;
    pthread_cond_t  cv;
    pthread_mutex_init(&mtx, NULL);
    pthread_cond_init(&cv, NULL);

    FILE* outfile = fopen(outFileName, "wb");
    if (!outfile) {
        perror("fopen output");
        exit(1);
    }

    WriterContext ctx;
    ctx.outfile    = outfile;
    ctx.Dist       = Dist;
    ctx.n          = n;
    ctx.numV       = numV;
    ctx.numBlocks  = numBlocks;
    ctx.blockSize  = BLOCK_SIZE;
    ctx.ready      = ready;
    ctx.mutex      = &mtx;
    ctx.cond       = &cv;

    // launch writer thread
    pthread_t writerThread;
    pthread_create(&writerThread, NULL, writer_thread_func, &ctx);

    // 1) enqueue ALL Phase3_row + D2H copies
    for (int rowBlock = 0; rowBlock < numBlocks; ++rowBlock) {
        dim3 gridRow(numBlocks, 1);

        // compute this block-row in computeStream
        Phase3_row<<<gridRow, threadsPerBlock, 0, computeStream>>>(
            deviceDist, r, pitchOffset, rowBlock
        );

        // event: compute done for this rowBlock
        cudaEvent_t evCompute;
        cudaEventCreate(&evCompute);
        cudaEventRecord(evCompute, computeStream);

        // in copyStream, wait on evCompute, then D2H
        cudaStreamWaitEvent(copyStream, evCompute, 0);

        int rowStart = rowBlock * BLOCK_SIZE;
        size_t widthBytes = n * sizeof(int);
        int height = BLOCK_SIZE;

        cudaMemcpy2DAsync(
            Dist + rowStart * n,          // dst (host)
            n * sizeof(int),             // dst pitch
            (char*)deviceDist + rowStart * pitch, // src
            pitch,                       // src pitch
            widthBytes,
            height,
            cudaMemcpyDeviceToHost,
            copyStream
        );

        // record D2H completion event
        cudaEventRecord(copyEvents[rowBlock], copyStream);
        cudaEventDestroy(evCompute);
    }

    // 2) mark row-blocks ready as D2H finishes
    for (int rowBlock = 0; rowBlock < numBlocks; ++rowBlock) {
        cudaEventSynchronize(copyEvents[rowBlock]);
        cudaEventDestroy(copyEvents[rowBlock]);

        pthread_mutex_lock(&mtx);
        ready[rowBlock] = true;
        pthread_cond_broadcast(&cv);
        pthread_mutex_unlock(&mtx);
    }

    // 3) wait for writer to finish all rows
    pthread_join(writerThread, NULL);

    fclose(outfile);

    free(copyEvents);
    free(ready);
    pthread_mutex_destroy(&mtx);
    pthread_cond_destroy(&cv);

    cudaStreamSynchronize(computeStream);
    cudaStreamSynchronize(copyStream);
    cudaStreamDestroy(computeStream);
    cudaStreamDestroy(copyStream);

    cudaFree(deviceDist);
    cudaHostUnregister(Dist);
}

int main(int argc, char* argv[]) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s input.bin output.bin\n", argv[0]);
        return 1;
    }

    struct timespec start_io, end_io;
    struct timespec start_total, end_total;
    double io_time = 0.0;
    double total_time = 0.0;

    clock_gettime(CLOCK_MONOTONIC, &start_total);

    // Input I/O
    clock_gettime(CLOCK_MONOTONIC, &start_io);
    input(argv[1]);
    clock_gettime(CLOCK_MONOTONIC, &end_io);
    io_time += timeDiff(start_io, end_io);

    // Compute + overlapped output
    block_FW_streaming_write(argv[2]);

    clock_gettime(CLOCK_MONOTONIC, &end_total);
    total_time = timeDiff(start_total, end_total);

    printf("Input I/O time: %f sec\n", io_time);
    printf("Total time (including compute + overlapped output): %f sec\n", total_time);

    free(Dist);
    return 0;
}
