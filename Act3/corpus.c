#include <stdio.h>
#include <string.h>

// Calcula el promedio de un arreglo de enteros
float calcular_promedio(int arr[], int n) {
    int suma = 0;
    for(int i = 0; i < n; i++) {
        suma += arr[i];
    }
    return (float)suma / n;
}

// Busca un elemento en un arreglo de enteros
int buscar_elemento(int arr[], int n, int valor) {
    for(int i = 0; i < n; i++) {
        if(arr[i] == valor) return i;
    }
    return -1;
}

// Encuentra el máximo en un arreglo de enteros
int encontrar_maximo(int arr[], int n) {
    int max = arr[0];
    for(int i = 1; i < n; i++) {
        if(arr[i] > max) max = arr[i];
    }
    return max;
}

// Encuentra el mínimo en un arreglo de enteros
int encontrar_minimo(int arr[], int n) {
    int min = arr[0];
    for(int i = 1; i < n; i++) {
        if(arr[i] < min) min = arr[i];
    }
    return min;
}

// Invierte un arreglo de enteros
void invertir_arreglo(int arr[], int n) {
    for(int i = 0; i < n/2; i++) {
        int temp = arr[i];
        arr[i] = arr[n-1-i];
        arr[n-1-i] = temp;
    }
}

// Suma dos matrices cuadradas
void sumar_matrices(int a[][10], int b[][10], int c[][10], int n) {
    for(int i = 0; i < n; i++) {
        for(int j = 0; j < n; j++) {
            c[i][j] = a[i][j] + b[i][j];
        }
    }
}

// Multiplica dos matrices cuadradas
void multiplicar_matrices(int a[][10], int b[][10], int c[][10], int n) {
    for(int i = 0; i < n; i++) {
        for(int j = 0; j < n; j++) {
            c[i][j] = 0;
            for(int k = 0; k < n; k++) {
                c[i][j] += a[i][k] * b[k][j];
            }
        }
    }
}

// Calcula la longitud de una cadena
int longitud_cadena(char *cadena) {
    return strlen(cadena);
}

// Copia una cadena en otra
void copiar_cadena(char *destino, char *origen) {
    strcpy(destino, origen);
}

// Compara dos cadenas
int comparar_cadenas(char *c1, char *c2) {
    return strcmp(c1, c2);
}

// Convierte una cadena a mayúsculas
void convertir_mayusculas(char *cadena) {
    for(int i = 0; cadena[i]; i++) {
        if(cadena[i] >= 'a' && cadena[i] <= 'z') {
            cadena[i] -= 32;
        }
    }
}

// Convierte una cadena a minúsculas
void convertir_minusculas(char *cadena) {
    for(int i = 0; cadena[i]; i++) {
        if(cadena[i] >= 'A' && cadena[i] <= 'Z') {
            cadena[i] += 32;
        }
    }
}

// Cuenta las vocales en una cadena
int contar_vocales(char *cadena) {
    int count = 0;
    for(int i = 0; cadena[i]; i++) {
        char c = cadena[i];
        if(strchr("aeiouAEIOU", c)) count++;
    }
    return count;
}

// Cuenta las consonantes en una cadena
int contar_consonantes(char *cadena) {
    int count = 0;
    for(int i = 0; cadena[i]; i++) {
        char c = cadena[i];
        if(((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) && !strchr("aeiouAEIOU", c)) {
            count++;
        }
    }
    return count;
}

// Calcula el factorial de un número
int calcular_factorial(int n) {
    int f = 1;
    for(int i = 1; i <= n; i++) f *= i;
    return f;
}

// Calcula la potencia de un número
int calcular_potencia(int base, int exponente) {
    int resultado = 1;
    for(int i = 0; i < exponente; i++) resultado *= base;
    return resultado;
}

// Calcula el máximo común divisor
int calcular_mcd(int a, int b) {
    while(b != 0) {
        int temp = b;
        b = a % b;
        a = temp;
    }
    return a;
}

// Calcula el mínimo común múltiplo
int calcular_mcm(int a, int b) {
    return (a * b) / calcular_mcd(a, b);
}

// Ordena un arreglo con burbuja
void ordenar_burbuja(int arr[], int n) {
    for(int i = 0; i < n-1; i++) {
        for(int j = 0; j < n-i-1; j++) {
            if(arr[j] > arr[j+1]) {
                int temp = arr[j];
                arr[j] = arr[j+1];
                arr[j+1] = temp;
            }
        }
    }
}

// Ordena un arreglo con selección
void ordenar_seleccion(int arr[], int n) {
    for(int i = 0; i < n-1; i++) {
        int min = i;
        for(int j = i+1; j < n; j++) {
            if(arr[j] < arr[min]) min = j;
        }
        int temp = arr[i];
        arr[i] = arr[min];
        arr[min] = temp;
    }
}

// Ordena un arreglo con inserción
void ordenar_insercion(int arr[], int n) {
    for(int i = 1; i < n; i++) {
        int key = arr[i];
        int j = i-1;
        while(j >= 0 && arr[j] > key) {
            arr[j+1] = arr[j];
            j--;
        }
        arr[j+1] = key;
    }
}

// Busca binariamente en un arreglo ordenado
int buscar_binario(int arr[], int n, int valor) {
    int izq = 0, der = n-1;
    while(izq <= der) {
        int mid = (izq + der) / 2;
        if(arr[mid] == valor) return mid;
        else if(arr[mid] < valor) izq = mid+1;
        else der = mid-1;
    }
    return -1;
}

// Suma los elementos de un arreglo
int sumar_arreglo(int arr[], int n) {
    int suma = 0;
    for(int i = 0; i < n; i++) suma += arr[i];
    return suma;
}

// Resta los elementos de un arreglo
int restar_arreglo(int arr[], int n) {
    int resta = arr[0];
    for(int i = 1; i < n; i++) resta -= arr[i];
    return resta;
}

// Multiplica los elementos de un arreglo
int multiplicar_arreglo(int arr[], int n) {
    int producto = 1;
    for(int i = 0; i < n; i++) producto *= arr[i];
    return producto;
}

// Calcula el promedio de una matriz
float promedio_matriz(int a[][10], int n) {
    int suma = 0, count = 0;
    for(int i = 0; i < n; i++) {
        for(int j = 0; j < n; j++) {
            suma += a[i][j];
            count++;
        }
    }
    return (float)suma / count;
}

// Encuentra un carácter en una cadena
int encontrar_caracter(char *cadena, char c) {
    for(int i = 0; cadena[i]; i++) {
        if(cadena[i] == c) return i;
    }
    return -1;
}

// Invierte una cadena
void invertir_cadena(char *cadena) {
    int n = strlen(cadena);
    for(int i = 0; i < n/2; i++) {
        char temp = cadena[i];
        cadena[i] = cadena[n-1-i];
        cadena[n-1-i] = temp;
    }
}

// Cuenta palabras en una cadena
int contar_palabras(char *cadena) {
    int count = 0;
    char *token = strtok(cadena, " ");
    while(token) {
        count++;
        token = strtok(NULL, " ");
    }
    return count;
}

// Verifica si un número es primo
int es_primo(int n) {
    if(n < 2) return 0;
    for(int i = 2; i*i <= n; i++) {
        if(n % i == 0) return 0;
    }
    return 1;
}

// Genera la serie de Fibonacci
void serie_fibonacci(int n) {
    int a = 0, b = 1;
    for(int i = 0; i < n; i++) {
        printf("%d ", a);
        int temp = a + b;
        a = b;
        b = temp;
    }
}

// Calcula el área de un círculo
