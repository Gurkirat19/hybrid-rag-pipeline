// Copied from nicoburniske/muse-frontend src/lib/component/ (GPL-3.0;
// see ../LICENSE.muse-frontend). Only import paths adapted.
import { cn } from '@/lib/utils'

function Skeleton({ className, ...props }: React.HTMLAttributes<HTMLDivElement>) {
   return <div className={cn('animate-pulse rounded-md bg-muted', className)} {...props} />
}

export { Skeleton }
