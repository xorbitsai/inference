'use client';

import { createContext, useContext, type ReactNode } from 'react';
import type { GenerationTask } from '@/lib/generation-tasks';

export interface GenerationContextValue {
  tasks: GenerationTask[] | null;
  unavailable: boolean;
  update: (task: GenerationTask) => void;
  refresh: () => void;
  open: (id?: string) => void;
  watch: (id: string) => () => void;
  launcher: ReactNode;
}
export const GenerationContext = createContext<GenerationContextValue | null>(null);
export const useGenerationTasks = () => useContext(GenerationContext);
