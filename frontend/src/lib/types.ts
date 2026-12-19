// Prettify copied from nicoburniske/muse-frontend src/util/Types.ts.
export type Prettify<T> = {
   [K in keyof T]: T[K]
} & {}
