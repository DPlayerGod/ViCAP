import {useEffect, useId, useRef, useState, type KeyboardEvent, type ReactNode} from 'react';
import {Check, ChevronDown} from 'lucide-react';

export interface DropdownOption {
  value: string;
  label: string;
  color?: string;
  disabled?: boolean;
  divider?: boolean; // vẽ vạch ngăn phía dưới mục này
}

/** Menu thả xuống thay cho <select> gốc: cùng kiểu với chip / field, đóng khi bấm ra ngoài hoặc Esc,
 *  điều khiển bằng phím mũi tên, Enter, Home, End. */
export default function Dropdown({value, options, onChange, trigger, ariaLabel, className = '', align = 'left'}: {
  value: string;
  options: DropdownOption[];
  onChange: (value: string) => void;
  trigger: ReactNode;
  ariaLabel: string;
  className?: string;
  align?: 'left' | 'right';
}) {
  const [open, setOpen] = useState(false);
  const [focus, setFocus] = useState(-1);
  const root = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const listId = useId();
  const enabled = options.map((o, i) => (o.disabled ? -1 : i)).filter(i => i >= 0);

  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent) => { if (!root.current?.contains(e.target as Node)) setOpen(false); };
    document.addEventListener('mousedown', close);
    return () => document.removeEventListener('mousedown', close);
  }, [open]);

  const show = () => {
    const current = options.findIndex(o => o.value === value && !o.disabled);
    setFocus(current >= 0 ? current : enabled[0] ?? -1);
    setOpen(true);
  };
  const choose = (i: number) => {
    const o = options[i];
    if (!o || o.disabled) return;
    onChange(o.value);
    setOpen(false);
    button.current?.focus();
  };
  const step = (dir: 1 | -1) => {
    const pos = enabled.indexOf(focus);
    setFocus(enabled[(pos + dir + enabled.length) % enabled.length] ?? -1);
  };
  const onKey = (e: KeyboardEvent) => {
    if (!open) {
      if (['ArrowDown', 'ArrowUp', 'Enter', ' '].includes(e.key)) { e.preventDefault(); show(); }
      return;
    }
    const keys: Record<string, () => void> = {
      ArrowDown: () => step(1),
      ArrowUp: () => step(-1),
      Home: () => setFocus(enabled[0] ?? -1),
      End: () => setFocus(enabled[enabled.length - 1] ?? -1),
      Enter: () => choose(focus),
      ' ': () => choose(focus),
      Escape: () => { setOpen(false); button.current?.focus(); },
      Tab: () => setOpen(false),
    };
    const run = keys[e.key];
    if (run) { if (e.key !== 'Tab') e.preventDefault(); run(); }
  };

  return (
    <div ref={root} className="dropdown" onKeyDown={onKey}>
      <button
        ref={button}
        type="button"
        className={`dropdown-trigger ${className} ${open ? 'open' : ''}`}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={open ? listId : undefined}
        aria-label={ariaLabel}
        aria-activedescendant={open && focus >= 0 ? `${listId}-${focus}` : undefined}
        onClick={() => (open ? setOpen(false) : show())}
      >
        {trigger}
        <ChevronDown size={13} aria-hidden="true" className="dropdown-chevron"/>
      </button>
      {open && (
        <ul id={listId} role="listbox" aria-label={ariaLabel} className={`dropdown-menu ${align === 'right' ? 'right' : ''}`}>
          {options.map((o, i) => (
            <li key={o.value} className={o.divider ? 'divider' : ''}>
              <div
                id={`${listId}-${i}`}
                role="option"
                aria-selected={o.value === value}
                aria-disabled={o.disabled || undefined}
                className={`dropdown-option ${i === focus ? 'focused' : ''}`}
                onMouseEnter={() => !o.disabled && setFocus(i)}
                onMouseDown={e => e.preventDefault()}
                onClick={() => choose(i)}
              >
                {o.color && <span className="color-dot" style={{background: o.color}}/>}
                <span>{o.label}</span>
                {o.value === value && <Check size={14} className="dropdown-check" aria-hidden="true"/>}
              </div>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
