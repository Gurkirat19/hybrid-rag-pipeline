// cn() copied from nicoburniske/muse-frontend src/util/Utils.ts
// (its Spotify/GraphQL helpers dropped — only cn is used by the UI kit).
import { clsx, type ClassValue } from 'clsx'
import { twMerge } from 'tailwind-merge'

export function cn(...inputs: ClassValue[]) {
   return twMerge(clsx(inputs))
}
