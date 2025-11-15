#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#define PNG_NO_SETJMP
#include <sched.h>
#include <assert.h>
#include <png.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <queue>
#include <unistd.h>
#include <emmintrin.h>

typedef struct {
    void (*function)(void *);
    void *argument;
} threadpool_task_t;

typedef struct {
    // Threads
    pthread_t *threads;
    pthread_cond_t notify;
    int thread_count;

    // Task Queue
    std::queue<threadpool_task_t> task_queue;
    pthread_mutex_t queue_lock;

    // Thread pool attribute
    int shutdown;

} threadpool_t;

static void *threadpool_thread(void *threadpool);

threadpool_t *threadpool_create(int thread_count) {
    assert(thread_count > 0);
    threadpool_t *pool = new threadpool_t();

    // Initialize thread_pool attr
    pool->thread_count = 0;
    pool->shutdown = 0;

    // Allocate array of threads 
    pool->threads = new pthread_t[thread_count];

    // Initialize mutex and conditional variable
    pthread_mutex_init(&(pool->queue_lock), nullptr);
    pthread_cond_init(&(pool->notify), nullptr);

    // Start worker threads
    for(int i = 0 ; i < thread_count ; i++) {
        pthread_create(&(pool->threads[i]), nullptr, threadpool_thread, (void *)pool);
        pool->thread_count++;
    }
    return pool;
}

static void *threadpool_thread(void *threadpool) {
    threadpool_t *pool = (threadpool_t *)threadpool;
    threadpool_task_t task;

    while(1) {
        // Lock on task queue
        pthread_mutex_lock(&(pool->queue_lock));

        while(pool->task_queue.empty() && !pool->shutdown) {
            pthread_cond_wait(&(pool->notify), &(pool->queue_lock));
        }
        
        // Implement graceful shutdown
        // Behavior: Threadpool won't shutdown until task queue is empty!
        if (pool->shutdown && pool->task_queue.empty())
            break;
        
        // Grab the task on task queue
        task = pool->task_queue.front();
        pool->task_queue.pop();

        // Unlock task queue
        pthread_mutex_unlock(&(pool->queue_lock));

        // Do task!
        (*(task.function))(task.argument);
    }   

    pthread_mutex_unlock(&(pool->queue_lock));
    pthread_exit(nullptr);
    return nullptr;
}

int threadpool_add_task(threadpool_t *pool, void (*function)(void *), void *argument) {
    if (pool == nullptr || function == nullptr)
        return 0;
    pthread_mutex_lock(&(pool->queue_lock));
    if(!pool->shutdown){
        threadpool_task_t task;
        task.function = function;
        task.argument = argument;
        pool->task_queue.push(task);
        pthread_cond_signal(&(pool->notify));
    }
    pthread_mutex_unlock(&(pool->queue_lock));
    return 1;
}

void threadpool_destroy(threadpool_t *pool) {
    if (pool == nullptr)
        return;
    pthread_mutex_lock(&(pool->queue_lock));
    if (!pool->shutdown) {
        pool->shutdown = 1;
        pthread_cond_broadcast(&(pool->notify));
    }
    pthread_mutex_unlock(&(pool->queue_lock));
    for(int i = 0 ; i < pool->thread_count ; i++) {
        pthread_join(pool->threads[i], nullptr);
    }
}

void threadpool_free(threadpool_t *pool) {
    if (pool == nullptr)
        return;
    if (pool->threads) {
        delete pool->threads;
        pthread_mutex_lock(&(pool->queue_lock));
        pthread_mutex_destroy(&(pool->queue_lock));
        pthread_cond_destroy(&(pool->notify));
    }
    delete pool;
}

void write_png(const char* filename, int iters, int width, int height, const int* buffer) {
    FILE* fp = fopen(filename, "wb");
    assert(fp);
    png_structp png_ptr = png_create_write_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
    assert(png_ptr);
    png_infop info_ptr = png_create_info_struct(png_ptr);
    assert(info_ptr);
    png_init_io(png_ptr, fp);
    png_set_IHDR(png_ptr, info_ptr, width, height, 8, PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE,
                 PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_set_filter(png_ptr, 0, PNG_NO_FILTERS);
    png_write_info(png_ptr, info_ptr);
    png_set_compression_level(png_ptr, 1);
    size_t row_size = 3 * width * sizeof(png_byte);
    png_bytep row = (png_bytep)malloc(row_size);
    for (int y = 0; y < height; ++y) {
        memset(row, 0, row_size);
        for (int x = 0; x < width; ++x) {
            int p = buffer[(height - 1 - y) * width + x];
            png_bytep color = row + x * 3;
            if (p != iters) {
                if (p & 16) {
                    color[0] = 240;
                    color[1] = color[2] = p % 16 * 16;
                } else {
                    color[0] = p % 16 * 16;
                }
            }
        }
        png_write_row(png_ptr, row);
    }
    free(row);
    png_write_end(png_ptr, NULL);
    png_destroy_write_struct(&png_ptr, &info_ptr);
    fclose(fp);
}

int iters;
double left;
double right;
double lower;
double upper;
int width;
int height;
double width_interval;
double height_interval;
int *image;
int *coord;

typedef struct {
    int start;
    int size;
} args;



void mandelbrot_subset(void *arg) {
    args* argument = (args*) arg;
    int offset = argument->start;
    int total_pixels = argument->size;

    int repeats[2] = {0,0};
    bool finished[2] = {true, true};
    unsigned long long coord[2] = {0, 0};
    int end_offset = offset + total_pixels;

    __m128d x0 = _mm_setzero_pd();
    __m128d y0 = _mm_setzero_pd();
    __m128d x = _mm_setzero_pd();
    __m128d y = _mm_setzero_pd();
    __m128d xx = _mm_setzero_pd();
    __m128d yy = _mm_setzero_pd();
    __m128d length_squared = _mm_setzero_pd();

    while(1) {  
        if(finished[0]) {
            // init next pixel
            if (offset >= end_offset)
                break;
            coord[0] = offset;
            y0[0] = offset / width * height_interval + lower;
            x0[0] = offset % width * width_interval + left;
            x[0] = y[0] = xx[0] = yy[0] = length_squared[0] = 0;
            offset++;
            repeats[0] = 0;
            finished[0] = false;
        }
        if(finished[1]) {
            // init next pixel
            if (offset >= end_offset)
                break;
            coord[1] = offset;
            y0[1] = offset / width * height_interval + lower;
            x0[1] = offset % width * width_interval + left;
            x[1] = y[1] = xx[1] = yy[1] = length_squared[1] = 0;
            offset++;
            repeats[1] = 0;
            finished[1] = false;
        }
        while(1) {
            __m128d xy = _mm_mul_pd(x, y);
            xx = _mm_mul_pd(x, x);
            yy = _mm_mul_pd(y, y);

            y = _mm_add_pd(_mm_add_pd(xy, xy), y0);
            x = _mm_add_pd(_mm_sub_pd(xx, yy), x0);

            length_squared = _mm_add_pd(xx, yy);
            if (!(repeats[0] < iters && length_squared[0] < 4)) {
                // set color
                image[coord[0]] = repeats[0];
                finished[0] = true;
            } else {
                repeats[0]++;
            }
            if (!(repeats[1] < iters && length_squared[1] < 4)) {
                // set color
                image[coord[1]] = repeats[1];
                finished[1] = true;
            } else {
                repeats[1]++;
            }
            if(finished[0] | finished[1])
                break;
        }
    }

    for (int i = 0 ; i < 2 ; i++) {
        if (!finished[i]) {
            double _x0 = x0[i];
            double _y0 = y0[i];
            double _x = x[i];
            double _y = y[i];
            double _length_squared = length_squared[i];
            while (repeats[i] < iters && _length_squared < 4) {
                double temp = _x * _x - _y * _y + _x0;
                _y = 2 * _x * _y + _y0;
                _x = temp;
                _length_squared = _x * _x + _y * _y;
                ++repeats[i];
            }
        image[coord[i]] = repeats[i];
        }
    }
}

int main(int argc, char** argv) {
    /* detect how many CPUs are available */
    cpu_set_t cpu_set;
    sched_getaffinity(0, sizeof(cpu_set), &cpu_set);
    int ncpus = CPU_COUNT(&cpu_set);
    // printf("%d cpus available\n", CPU_COUNT(&cpu_set));

    /* argument parsing */
    assert(argc == 9);
    const char* filename = argv[1];
    iters = strtol(argv[2], 0, 10);
    left = strtod(argv[3], 0);
    right = strtod(argv[4], 0);
    lower = strtod(argv[5], 0);
    upper = strtod(argv[6], 0);
    width = strtol(argv[7], 0, 10);
    height = strtol(argv[8], 0, 10);
    width_interval = (right - left) / width;
    height_interval = (upper - lower) / height;

    /* allocate memory for image */
    image = (int*)malloc(width * height * sizeof(int));
    assert(image);

    unsigned long long img_size = width * height;    
    
    /* Tuning parameters */
    // a thread calculate "avg_size" number of pixels at a time
    int avg_size = 5000;
    int n_tasks = img_size / avg_size + 1;
    avg_size = img_size / n_tasks;
    int overflow_size = img_size % n_tasks;
    int overflow_thred = n_tasks - overflow_size;

    /* Thread pool related*/
    // create a thread pool
    threadpool_t *pool = threadpool_create(ncpus);
    // add tasks to thread pool
    int partition_size = avg_size;
    int offset = 0;
    args argument[n_tasks];

    for(int i = 0 ; i < n_tasks ; i++) {
        if (i >= overflow_thred) {
            partition_size = avg_size + 1;
            offset = i * avg_size + i - overflow_thred;
        } else {
            offset = i * avg_size;
        }
        argument[i] = {
            .start = offset,
            .size = partition_size
        };
        threadpool_add_task(pool, &mandelbrot_subset, (void*)&(argument[i]));
    }
    // shutdown thread pool
    threadpool_destroy(pool);

    /* draw and cleanup */
    write_png(filename, iters, width, height, image);
    // free resources
    threadpool_free(pool);
    free(image);
}
