'use client';

import * as React from 'react';
import { useState, useRef, useEffect, useCallback, useLayoutEffect, useId } from 'react';
import { createPortal } from 'react-dom';
import { cn } from '@/lib/utils';
import { ChevronDown, Check, X } from 'lucide-react';
import { useI18n } from '@/contexts/i18n-context';

const DROPDOWN_VIEWPORT_PADDING = 8;

export type SelectValue = string | number;

export interface SelectOption<T extends SelectValue = SelectValue> {
  value: T;
  label: string;
  disabled?: boolean;
  description?: string;
  prefix?: React.ReactNode;
  suffix?: React.ReactNode;
}

interface SelectProps<T extends SelectValue = SelectValue> {
  value?: T;
  onChange?: (value: T | undefined) => void;

  options?: SelectOption<T>[];
  placeholder?: string;
  className?: string;
  disabled?: boolean;

  error?: boolean;

  showSearch?: boolean;
  searchPlaceholder?: string;
  allowClear?: boolean;
  allowCustom?: boolean;
  customPlaceholder?: string;
  customButtonText?: string;
  onCustomAdd?: (value: string) => void;
  dropdownAutoWidth?: boolean;

  id?: string;
  'aria-label'?: string;
  'aria-labelledby'?: string;
}

export function Select<T extends SelectValue = SelectValue>({
  value,
  onChange,
  options = [],
  placeholder,
  className,
  disabled,
  error,

  showSearch,
  searchPlaceholder,
  allowClear = true,
  allowCustom,
  customPlaceholder,
  customButtonText,
  onCustomAdd,
  dropdownAutoWidth = false,
  id,
  'aria-label': ariaLabel,
  'aria-labelledby': ariaLabelledBy,
}: SelectProps<T>) {
  const { t } = useI18n();

  const _customPlaceholder = customPlaceholder || 'Select...';

  const _customButtonText = customButtonText || t('common.add');

  const [open, setOpen] = useState(false);

  const [dropdownDirection, setDropdownDirection] = useState<'down' | 'up'>('down');

  const [customValue, setCustomValue] = useState('');

  const [searchValue, setSearchValue] = useState('');

  const [activeIndex, setActiveIndex] = useState(-1);

  // Reset everything the listbox owns. Every closing path uses it so a stale
  // active option can never be committed by a later Enter.
  const closeList = useCallback(() => {
    setOpen(false);
    setActiveIndex(-1);
    setSearchValue('');
  }, []);

  const listboxId = useId();
  const buttonRef = useRef<HTMLDivElement>(null);

  const containerRef = useRef<HTMLDivElement>(null);

  const dropdownRef = useRef<HTMLDivElement>(null);

  const optionsContainerRef = useRef<HTMLDivElement>(null);

  const autoDropdownWidthRef = useRef<number | undefined>(undefined);

  const [dropdownStyle, setDropdownStyle] = useState<React.CSSProperties>();

  const hasDropdownStyle = dropdownStyle !== undefined;

  const optionLayoutKey = JSON.stringify(
    options.map((option) => [
      option.value,
      option.label,
      option.description,
      Boolean(option.prefix),
      Boolean(option.suffix),
    ])
  );

  const updateDropdownPosition = useCallback(() => {
    if (!buttonRef.current) return;

    const buttonRect = buttonRef.current.getBoundingClientRect();
    const spaceBelow = window.innerHeight - buttonRect.bottom - 50;
    const spaceAbove = buttonRect.top - 50;
    const direction = spaceBelow < 200 && spaceAbove > spaceBelow ? 'up' : 'down';

    setDropdownDirection(direction);
    const dropdownWidth = dropdownAutoWidth
      ? Math.max(buttonRect.width, autoDropdownWidthRef.current ?? 0)
      : buttonRect.width;
    let dropdownLeft = buttonRect.left;

    if (dropdownAutoWidth) {
      dropdownLeft = Math.max(
        DROPDOWN_VIEWPORT_PADDING,
        Math.min(buttonRect.left, window.innerWidth - DROPDOWN_VIEWPORT_PADDING - dropdownWidth)
      );
    }

    setDropdownStyle({
      left: dropdownLeft,
      top: direction === 'down' ? buttonRect.bottom + 4 : buttonRect.top - 4,
      width: dropdownWidth,
      minWidth: buttonRect.width,
      transform: direction === 'up' ? 'translateY(-100%)' : undefined,
    });
  }, [dropdownAutoWidth]);

  // Handle clicking outside to close the dropdown
  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      const target = event.target as Node;

      if (
        containerRef.current &&
        !containerRef.current.contains(target) &&
        !dropdownRef.current?.contains(target)
      ) {
        closeList();
      }
    };

    if (open) {
      document.addEventListener('mousedown', handleClickOutside);
    }

    return () => {
      document.removeEventListener('mousedown', handleClickOutside);
    };
  }, [open, closeList]);

  // Check if the dropdown menu should expand up or down
  useEffect(() => {
    if (!open) return;

    updateDropdownPosition();
    window.addEventListener('resize', updateDropdownPosition);
    window.addEventListener('scroll', updateDropdownPosition, true);

    return () => {
      window.removeEventListener('resize', updateDropdownPosition);
      window.removeEventListener('scroll', updateDropdownPosition, true);
    };
  }, [open, updateDropdownPosition]);

  useLayoutEffect(() => {
    const dropdown = dropdownRef.current;
    const optionsContainer = optionsContainerRef.current;

    if (!open || !dropdownAutoWidth || !dropdown || !optionsContainer) return;

    const optionElements = Array.from(
      optionsContainer.querySelectorAll<HTMLElement>('[data-slot="select-option"]')
    );

    if (optionElements.length === 0) return;

    const originalWidths = optionElements.map((option) => option.style.width);
    let widestOptionWidth = 0;

    // Measure the complete rendered option structure without letting its
    // intrinsic width affect the visible dropdown layout.
    try {
      optionElements.forEach((option) => {
        option.style.width = 'max-content';
        widestOptionWidth = Math.max(widestOptionWidth, option.getBoundingClientRect().width);
      });
    } finally {
      optionElements.forEach((option, index) => {
        option.style.width = originalWidths[index];
      });
    }

    const optionsContainerStyle = window.getComputedStyle(optionsContainer);
    const optionsContainerPadding =
      Number.parseFloat(optionsContainerStyle.paddingLeft) +
      Number.parseFloat(optionsContainerStyle.paddingRight);
    const scrollbarWidth = optionsContainer.offsetWidth - optionsContainer.clientWidth;
    const dropdownBorderWidth = dropdown.offsetWidth - dropdown.clientWidth;
    const measuredWidth = Math.ceil(
      widestOptionWidth + optionsContainerPadding + scrollbarWidth + dropdownBorderWidth
    );

    if (autoDropdownWidthRef.current === measuredWidth) return;

    autoDropdownWidthRef.current = measuredWidth;
    updateDropdownPosition();
  }, [dropdownAutoWidth, hasDropdownStyle, open, optionLayoutKey, updateDropdownPosition]);

  useEffect(() => {
    const dropdown = dropdownRef.current;

    if (!dropdown) return;

    // Keep portal dropdown scrolling inside the menu instead of letting Dialog's
    // document-level scroll lock treat it as an outside interaction.
    const stopScrollPropagation = (event: Event) => event.stopPropagation();

    dropdown.addEventListener('wheel', stopScrollPropagation);
    dropdown.addEventListener('touchmove', stopScrollPropagation);

    return () => {
      dropdown.removeEventListener('wheel', stopScrollPropagation);
      dropdown.removeEventListener('touchmove', stopScrollPropagation);
    };
  }, [open, dropdownStyle]);

  // A combobox without a name is unusable with a screen reader. Call sites may
  // pass aria-label/aria-labelledby; FormField also associates its <label>. The
  // placeholder is the last resort: most call sites (and every FormField, which
  // forwards the field label) already set one.
  const accessibleLabel = ariaLabel ?? (placeholder || undefined);

  const selectedOption = options.find((opt) => opt.value === value);
  const hasValue = value !== undefined && value !== null && String(value) !== '';

  const filteredOptions = options.filter((option) => {
    if (!showSearch || !searchValue.trim()) {
      return true;
    }

    const keyword = searchValue.toLowerCase();

    return (
      option.label.toLowerCase().includes(keyword) ||
      String(option.value).toLowerCase().includes(keyword) ||
      option.description?.toLowerCase().includes(keyword)
    );
  });

  // Disabled options are never keyboard targets: neither the initial active
  // option nor ArrowUp/ArrowDown may land on one.
  const enabledIndexes = filteredOptions.reduce<number[]>((indexes, option, index) => {
    if (!option.disabled) indexes.push(index);

    return indexes;
  }, []);

  const initialActiveIndex = () => {
    const selected = filteredOptions.findIndex(
      (option) => option.value === value && !option.disabled
    );

    return selected >= 0 ? selected : (enabledIndexes[0] ?? -1);
  };

  // Radix dialogs dismiss on Escape from a `document` capture listener, which no
  // React bubble handler can intercept: an unusable listbox plus a dismissed
  // dialog (and its lost form state) is what a plain `preventDefault()` here
  // produced. While the listbox is open, claim the key at the window capture
  // phase, which runs before any document listener.
  useEffect(() => {
    if (!open) return;

    const onEscape = (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented) return;

      // Focus can sit on the body while the listbox is open (clicking the list
      // padding, its scrollbar or a disabled option). That target is still ours:
      // returning here would let Radix dismiss an enclosing dialog instead.
      const target = event.target as Node | null;
      const inside =
        !target ||
        target === document.body ||
        target === document.documentElement ||
        !!containerRef.current?.contains(target) ||
        !!dropdownRef.current?.contains(target);

      if (!inside) return;

      event.preventDefault();
      event.stopPropagation();
      closeList();
    };

    window.addEventListener('keydown', onEscape, true);

    return () => window.removeEventListener('keydown', onEscape, true);
  }, [open, closeList]);

  const handleOptionClick = (option: SelectOption<T>) => {
    if (disabled || option.disabled) return;

    onChange?.(option.value);

    setSearchValue('');
    setActiveIndex(-1);
    setOpen(false);
  };

  const openAndActivate = () => {
    setActiveIndex(initialActiveIndex());
    setOpen(true);
  };

  const moveActive = (delta: number) => {
    setActiveIndex((current) => {
      if (enabledIndexes.length === 0) return -1;

      const position = enabledIndexes.indexOf(current);

      if (position < 0) {
        return delta > 0 ? enabledIndexes[0] : enabledIndexes[enabledIndexes.length - 1];
      }

      return enabledIndexes[Math.min(enabledIndexes.length - 1, Math.max(0, position + delta))];
    });
  };

  const activateOption = () => {
    const index = activeIndex >= 0 ? activeIndex : initialActiveIndex();
    const option = filteredOptions[index];

    if (option && !option.disabled) handleOptionClick(option);
  };

  const handleKeyDown = (event: React.KeyboardEvent<HTMLElement>) => {
    // Keys that bubble from the clear button or from a portaled option belong to
    // that control: acting on them would cancel its own activation.
    if (disabled || event.target !== event.currentTarget) return;

    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();

      if (open) moveActive(event.key === 'ArrowDown' ? 1 : -1);
      else openAndActivate();
    } else if (event.key === 'Enter' || (event.key === ' ' && !showSearch)) {
      event.preventDefault();

      if (open) activateOption();
      else openAndActivate();
    } else if (event.key === 'Escape' && open) {
      // The window capture listener above handles the dialog case; this keeps a
      // key that did not originate inside this control from leaving the listbox.
      event.preventDefault();
      event.stopPropagation();
      closeList();
    } else if (event.key === 'Tab' && open) {
      closeList();
    }
  };

  // Keep the active option visible: `max-h-60` lists can hold dozens of entries
  // and aria-activedescendant alone gives a sighted keyboard user no feedback.
  useEffect(() => {
    // Wait for the portal: it only renders once the dropdown position is known.
    if (!open || activeIndex < 0 || !hasDropdownStyle) return;

    const option = document.getElementById(`${listboxId}-option-${activeIndex}`);

    // jsdom has no scrollIntoView; the guard keeps the tests honest.
    option?.scrollIntoView?.({ block: 'nearest' });
  }, [open, activeIndex, hasDropdownStyle, listboxId]);

  // Only reference an option id while the portal actually renders that option.
  const activeOptionId =
    open && dropdownStyle && filteredOptions[activeIndex]
      ? `${listboxId}-option-${activeIndex}`
      : undefined;

  const handleClear = (e: React.MouseEvent) => {
    e.stopPropagation();

    if (disabled) return;

    onChange?.(undefined);

    closeList();
  };
  return (
    <div ref={containerRef} className={cn('relative', className)}>
      <div
        ref={buttonRef}
        id={showSearch ? undefined : id}
        role={showSearch ? undefined : 'combobox'}
        tabIndex={showSearch || disabled ? -1 : 0}
        aria-disabled={showSearch ? undefined : disabled || undefined}
        aria-label={showSearch ? undefined : accessibleLabel}
        aria-labelledby={showSearch ? undefined : ariaLabelledBy}
        aria-expanded={showSearch ? undefined : open}
        aria-haspopup={showSearch ? undefined : 'listbox'}
        aria-controls={!showSearch && open ? listboxId : undefined}
        aria-activedescendant={showSearch ? undefined : activeOptionId}
        onKeyDown={showSearch ? undefined : handleKeyDown}
        onBlur={(event) => {
          // The listbox is portaled, so leaving the trigger has to close it
          // explicitly; a browser default focus move (Tab) would otherwise leave
          // an orphan listbox with no focused owner.
          const next = event.relatedTarget as Node | null;

          // A null relatedTarget means focus fell to the body: clicking the
          // listbox padding, the empty state, a disabled option or its scrollbar
          // does that even though the interaction was inside the dropdown. Only
          // a real move to another element closes here; clicks outside are the
          // document mousedown handler's job.
          if (!next) return;

          if (containerRef.current?.contains(next) || dropdownRef.current?.contains(next)) return;

          closeList();
        }}
        onClick={() => {
          if (disabled) return;

          if (!showSearch) {
            if (open) {
              closeList();
            } else {
              openAndActivate();
            }
          }
        }}
        className={cn(
          'border-input flex h-9 w-full items-center justify-between rounded-md border bg-transparent px-3 py-1 text-sm outline-none transition-all',
          'focus-within:border-ring focus-within:ring-ring/50 focus-within:ring-[3px]',

          error &&
            'border-destructive focus-within:border-destructive focus-within:ring-destructive/40',

          !disabled && 'hover:text-accent-foreground',

          disabled && 'cursor-not-allowed opacity-50'
        )}
      >
        <div className="flex items-center gap-2 flex-1 min-w-0">
          {showSearch ? (
            <input
              value={open ? searchValue : selectedOption?.label || ''}
              id={id}
              role="combobox"
              aria-label={accessibleLabel}
              aria-labelledby={ariaLabelledBy}
              aria-expanded={open}
              aria-controls={open ? listboxId : undefined}
              aria-activedescendant={activeOptionId}
              aria-autocomplete="list"
              onChange={(e) => {
                if (disabled) return;

                // A new filter invalidates the active option; the next arrow key
                // starts from the first (or last) selectable match.
                setSearchValue(e.target.value);
                setActiveIndex(-1);

                if (!open) {
                  setOpen(true);
                }
              }}
              onKeyDown={handleKeyDown}
              onFocus={() => {
                if (disabled) return;

                openAndActivate();
              }}
              onBlur={(event) => {
                // Clicking the list padding or its scrollbar, or focus falling to
                // the body, must not clear what the user typed: those
                // interactions stay inside the control.
                const next = event.relatedTarget as Node | null;

                if (!next || dropdownRef.current?.contains(next)) return;

                setTimeout(() => {
                  setSearchValue('');
                }, 100);
              }}
              placeholder={selectedOption?.label || placeholder || searchPlaceholder || 'Search...'}
              disabled={disabled}
              className="w-full bg-transparent text-sm outline-none placeholder:text-muted-foreground disabled:cursor-not-allowed"
              onClick={(e) => {
                e.stopPropagation();

                // Selecting an option keeps focus on the input, so clicking it
                // again fires no focus event: reopen here or the control can
                // only be reopened by tabbing away and back.
                if (!disabled && !open) openAndActivate();
              }}
            />
          ) : selectedOption ? (
            <div className="flex items-center gap-1 min-w-0 flex-1">
              {!!selectedOption.prefix && <span className="shrink-0">{selectedOption.prefix}</span>}
              <span className="font-medium truncate">{selectedOption.label}</span>
            </div>
          ) : (
            <span className="text-muted-foreground truncate">{placeholder || 'Select...'}</span>
          )}
        </div>

        {allowClear && hasValue ? (
          <button
            type="button"
            aria-label={t('common.clear')}
            onClick={handleClear}
            className={cn(
              'flex h-4 w-4 flex-shrink-0 items-center justify-center rounded-full text-muted-foreground transition-colors',
              !disabled && 'hover:bg-muted hover:text-foreground'
            )}
            disabled={disabled}
          >
            <X className="h-3.5 w-3.5" />
          </button>
        ) : (
          <ChevronDown
            className={cn(
              'h-4 w-4 flex-shrink-0 text-muted-foreground transition-transform',
              open && 'rotate-180'
            )}
          />
        )}
      </div>

      {open &&
        dropdownStyle &&
        createPortal(
          <div
            ref={dropdownRef}
            id={listboxId}
            // A listbox must own option children; the empty state is a status
            // message instead.
            role={filteredOptions.length === 0 ? undefined : 'listbox'}
            data-slot="select-dropdown"
            style={dropdownStyle}
            className={cn(
              'pointer-events-auto fixed z-[9999] flex flex-col rounded-md border border-border bg-popover shadow-lg',
              dropdownDirection === 'up' && 'origin-bottom'
            )}
          >
            <div ref={optionsContainerRef} className="max-h-60 overflow-auto p-1">
              {filteredOptions.length === 0 ? (
                <div role="status" className="py-10 text-center text-sm text-muted-foreground">
                  {t('common.noOptions')}
                </div>
              ) : (
                filteredOptions.map((option, index) => (
                  <button
                    key={option.value}
                    id={`${listboxId}-option-${index}`}
                    data-slot="select-option"
                    role="option"
                    aria-selected={value === option.value}
                    type="button"
                    // Options are portaled outside an enclosing dialog's focus
                    // scope: keep focus on the combobox and drive them with
                    // aria-activedescendant instead of moving focus into them.
                    tabIndex={-1}
                    disabled={option.disabled}
                    onMouseDown={(event) => event.preventDefault()}
                    onClick={() => handleOptionClick(option)}
                    className={cn(
                      'w-full rounded-[4px] px-3 py-2 text-left text-sm transition-colors',
                      !option.disabled &&
                        (value === option.value
                          ? 'hover:bg-primary/10 hover:text-primary'
                          : 'hover:bg-accent hover:text-accent-foreground'),
                      index === activeIndex && 'bg-accent text-accent-foreground',
                      value === option.value && 'bg-primary/10 text-primary',
                      option.disabled && 'cursor-not-allowed text-muted-foreground opacity-50'
                    )}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex min-w-0 flex-1 items-center gap-1">
                        {!!option.prefix && <span className="shrink-0">{option.prefix}</span>}
                        <span className="truncate font-medium">{option.label}</span>
                      </div>

                      {option.suffix && (
                        <div className="flex-shrink-0 text-muted-foreground">{option.suffix}</div>
                      )}
                      <span className="flex h-4 w-4 flex-shrink-0 items-center justify-center">
                        {value === option.value && <Check className="h-4 w-4 text-primary" />}
                      </span>
                    </div>

                    {option.description && (
                      <div
                        className={cn(
                          'mt-1 text-xs text-muted-foreground',
                          option.disabled ? 'whitespace-normal break-words' : 'truncate'
                        )}
                      >
                        {option.description}
                      </div>
                    )}
                  </button>
                ))
              )}
            </div>

            {allowCustom && (
              <div className="flex shrink-0 gap-2 border-t border-border bg-muted/10 p-2">
                <input
                  type="text"
                  value={customValue}
                  onChange={(e) => setCustomValue(e.target.value)}
                  placeholder={_customPlaceholder}
                  className="border-input flex h-8 w-full rounded-md border bg-background px-3 py-1 text-sm shadow-sm outline-none transition-all placeholder:text-muted-foreground focus-visible:border-ring focus-visible:ring-ring/50 focus-visible:ring-[3px]"
                  onClick={(e) => e.stopPropagation()}
                  onKeyDown={(e) => {
                    e.stopPropagation();

                    if (e.key === 'Enter' && customValue.trim()) {
                      e.preventDefault();

                      onCustomAdd?.(customValue.trim());

                      setCustomValue('');
                      setOpen(false);
                    }
                  }}
                />

                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();

                    if (customValue.trim()) {
                      onCustomAdd?.(customValue.trim());

                      setCustomValue('');
                      setOpen(false);
                    }
                  }}
                  disabled={!customValue.trim()}
                  className="inline-flex h-8 shrink-0 items-center justify-center rounded-md bg-primary px-3 text-sm font-medium text-primary-foreground shadow transition-colors hover:bg-primary/90 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring disabled:pointer-events-none disabled:opacity-50"
                >
                  {_customButtonText}
                </button>
              </div>
            )}
          </div>,
          document.body
        )}
    </div>
  );
}

export {
  Select as SelectRadix,
  SelectGroup,
  SelectValue,
  SelectTrigger,
  SelectContent,
  SelectLabel,
  SelectItem,
  SelectSeparator,
  SelectScrollUpButton,
  SelectScrollDownButton,
} from './select-radix';
