import Image from 'next/image';
import { Cloud, Plug, Route } from 'lucide-react';
import { cn } from '@/lib/utils';
import { modelBrand, type Brand } from './brand';

type Props = {
  brand?: Brand;
  fallback?: 'local' | 'router' | 'external' | 'custom';
  className?: string;
};

export function BrandMark({ brand, fallback = 'custom', className }: Props) {
  const Icon = fallback === 'router' ? Route : fallback === 'external' ? Cloud : Plug;
  const src =
    brand === 'xinference' || (!brand && fallback === 'local')
      ? '/logo.png'
      : brand
        ? `/model-logos/${brand}.svg`
        : undefined;
  return (
    <span
      aria-hidden="true"
      className={cn(
        'inline-flex size-11 shrink-0 items-center justify-center rounded-xl',
        src
          ? 'bg-white ring-1 ring-inset ring-border/80 dark:ring-white/15'
          : fallback === 'router'
            ? 'bg-violet-500/10 text-violet-600 dark:text-violet-400'
            : 'bg-primary/[0.07] text-primary',
        className
      )}
    >
      {src ? (
        <Image
          unoptimized
          src={src}
          alt=""
          width={32}
          height={32}
          className="size-[65%] object-contain"
        />
      ) : (
        <Icon className="size-[54%]" />
      )}
    </span>
  );
}

// Omit the icon for unrecognized upstream IDs in compact model lists.
export function ModelMark({ id }: { id: string }) {
  const brand = modelBrand(id);
  return brand ? <BrandMark brand={brand} className="size-6 rounded-md ring-0" /> : null;
}
