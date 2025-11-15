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
#include <mpi.h>
#include <omp.h>
#include <emmintrin.h>

#define DATA_TAG 0
#define TERMINATE_TAG 1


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
double height_interval;
double width_interval;
int *image;

void mandelbrot_subset(int start_offset, int partition_size) {
    int offset = start_offset;
    int repeats[2] = {0,0};
    bool finished[2] = {true, true};
    unsigned long long coord[2] = {0, 0};
    int end_offset = start_offset + partition_size;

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

void calc_mandelbrot_set(int ncpus, int rank, int size) {
    
    #pragma omp parallel num_threads(ncpus)
    {
        #pragma omp for schedule(dynamic)
        for(int row = rank ; row < height ; row += size) {
            mandelbrot_subset(row * width , width);
        }
    }
    
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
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

    unsigned long long img_size = width * height;
    
    image = (int*)malloc(img_size * sizeof(int));
    int *final_image = (int*)malloc(img_size * sizeof(int));
    for(int i = 0 ; i < img_size ; i++){
        image[i] = 0;
    }
    assert(image);

    calc_mandelbrot_set(ncpus, rank, size);

    MPI_Reduce(image, final_image, width*height, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        /* draw and cleanup */
        write_png(filename, iters, width, height, final_image);
        free(image);
    } 

    MPI_Finalize();
    return 0;
}
