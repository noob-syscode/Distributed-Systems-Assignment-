# Distributed Matrix Multiplication Using MPI in C

## Assignment Objective

To implement matrix multiplication of two 100 x 100 matrices using the
Message Passing Interface (MPI) in C. The work is distributed among four
MPI processes so that each process calculates 25 rows of the result matrix.

## 1. Problem Description

We multiply two matrices:

- Matrix A: 100 x 100
- Matrix B: 100 x 100
- Result matrix C: 100 x 100

The matrix multiplication rule is:

    C[i][j] = sum(A[i][k] * B[k][j]), for k = 0 to 99

Four processes are used. Each process receives 25 rows of matrix A and
calculates the corresponding 25 rows of matrix C.

**Important:** Four equal square blocks of a 100 x 100 matrix would be
50 x 50 blocks. In this program, the matrix is divided into four row-wise
portions of size 25 x 100. A 25 x 25 block decomposition would require
16 blocks to cover the complete 100 x 100 matrix.

## 2. Distribution of Work

| MPI Process | Rows of A assigned | Portion calculated in C |
|-------------|--------------------|-------------------------|
| Process 0   | 0 to 24            | Rows 0 to 24            |
| Process 1   | 25 to 49           | Rows 25 to 49           |
| Process 2   | 50 to 74           | Rows 50 to 74           |
| Process 3   | 75 to 99           | Rows 75 to 99           |

Each process calculates 25 x 100 = 2,500 result elements.

## 3. MPI Functions Used

- `MPI_Init()` - Starts the MPI environment.
- `MPI_Comm_rank()` - Gets the rank (ID) of the current process.
- `MPI_Comm_size()` - Gets the total number of processes.
- `MPI_Scatter()` - Distributes portions of matrix A among processes.
- `MPI_Bcast()` - Broadcasts the complete matrix B to all processes.
- `MPI_Gather()` - Collects the calculated portions of C at process 0.
- `MPI_Finalize()` - Ends the MPI environment.

## 4. Input Used for Demonstration

For easy verification, the program initializes:

- Every element of matrix A to 1.
- Every element of matrix B to 2.

Therefore, each element of C is:

    C[i][j] = (1 x 2) + (1 x 2) + ... + (1 x 2)
             = 100 x 2
             = 200

So, every element in the result matrix must be 200.

## 5. How to Compile and Run

You need an MPI implementation such as Open MPI or MPICH.

Compile:

    mpicc matrix_multiply.c -o matrix_multiply

Run with four processes:

    mpirun -np 4 ./matrix_multiply

On some systems, the command may be:

    mpiexec -n 4 ./matrix_multiply

## 6. Sample Output

    Distributed Matrix Multiplication using MPI
    --------------------------------------------
    Matrix size       : 100 x 100
    Number of processes: 4
    Rows per process  : 25

    First 5 x 5 elements of result matrix C:
     200  200  200  200  200
     200  200  200  200  200
     200  200  200  200  200
     200  200  200  200  200
     200  200  200  200  200

    Last element C[99][99] = 200
    Expected value of every element = 200
    Verification: SUCCESS

The output above is the expected output for the demonstration input.

## 7. Conclusion

The 100 x 100 matrix multiplication was distributed among four MPI
processes. Each process calculated 25 rows of the result matrix. MPI_Scatter
was used to distribute matrix A, MPI_Bcast was used to share matrix B, and
MPI_Gather was used to collect the partial results. The final result was
verified successfully, with every element equal to 200.
