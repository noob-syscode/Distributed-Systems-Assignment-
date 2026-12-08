#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define N 100
#define PROCESS_COUNT 4
#define ROWS_PER_PROCESS (N / PROCESS_COUNT)

int main(int argc, char *argv[])
{
    int rank, size;
    int *A = NULL;
    int *B = NULL;
    int *C = NULL;
    int *local_A = NULL;
    int *local_C = NULL;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size != PROCESS_COUNT) {
        if (rank == 0) {
            printf("Please run this program with exactly 4 processes.\n");
            printf("Example: mpirun -np 4 ./matrix_multiply\n");
        }
        MPI_Finalize();
        return 1;
    }

    B = (int *)malloc(N * N * sizeof(int));
    local_A = (int *)malloc(ROWS_PER_PROCESS * N * sizeof(int));
    local_C = (int *)malloc(ROWS_PER_PROCESS * N * sizeof(int));

    if (rank == 0) {
        A = (int *)malloc(N * N * sizeof(int));
        C = (int *)malloc(N * N * sizeof(int));

        if (A == NULL || C == NULL) {
            printf("Memory allocation failed on process 0.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        /*
         * Example input:
         * Every element of A is 1.
         * Every element of B is 2.
         * Therefore, every element of C will be 100 * (1 * 2) = 200.
         */
        for (int i = 0; i < N * N; i++) {
            A[i] = 1;
            B[i] = 2;
        }
    }

    if (B == NULL || local_A == NULL || local_C == NULL) {
        printf("Memory allocation failed on process %d.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* Distribute 25 rows of matrix A to each process. */
    MPI_Scatter(
        A, ROWS_PER_PROCESS * N, MPI_INT,
        local_A, ROWS_PER_PROCESS * N, MPI_INT,
        0, MPI_COMM_WORLD
    );

    /* Send the complete matrix B to every process. */
    MPI_Bcast(B, N * N, MPI_INT, 0, MPI_COMM_WORLD);

    /* Each process calculates its assigned 25 rows of matrix C. */
    for (int i = 0; i < ROWS_PER_PROCESS; i++) {
        for (int j = 0; j < N; j++) {
            local_C[i * N + j] = 0;

            for (int k = 0; k < N; k++) {
                local_C[i * N + j] +=
                    local_A[i * N + k] * B[k * N + j];
            }
        }
    }

    /* Collect the 25 calculated rows from each process. */
    MPI_Gather(
        local_C, ROWS_PER_PROCESS * N, MPI_INT,
        C, ROWS_PER_PROCESS * N, MPI_INT,
        0, MPI_COMM_WORLD
    );

    if (rank == 0) {
        printf("\nDistributed Matrix Multiplication using MPI\n");
        printf("--------------------------------------------\n");
        printf("Matrix size       : %d x %d\n", N, N);
        printf("Number of processes: %d\n", size);
        printf("Rows per process  : %d\n", ROWS_PER_PROCESS);
        printf("\nFirst 5 x 5 elements of result matrix C:\n");

        for (int i = 0; i < 5; i++) {
            for (int j = 0; j < 5; j++) {
                printf("%4d ", C[i * N + j]);
            }
            printf("\n");
        }

        printf("\nLast element C[99][99] = %d\n", C[99 * N + 99]);
        printf("Expected value of every element = 200\n");
        printf("Verification: %s\n",
               (C[99 * N + 99] == 200) ? "SUCCESS" : "FAILED");
    }

    free(B);
    free(local_A);
    free(local_C);

    if (rank == 0) {
        free(A);
        free(C);
    }

    MPI_Finalize();
    return 0;
}
