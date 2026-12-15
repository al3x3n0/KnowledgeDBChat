import clsx from 'clsx';
import { Loader2 } from 'lucide-react';
import React from 'react';

interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'primary' | 'solid' | 'secondary' | 'ghost' | 'danger';
  size?: 'sm' | 'md' | 'lg';
  loading?: boolean;
  icon?: React.ReactNode;
  fullWidth?: boolean;
}

const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  (
    {
      children,
      variant = 'primary',
      size = 'md',
      loading = false,
      icon,
      fullWidth = false,
      className,
      disabled,
      ...props
    },
    ref
  ) => {
    const baseClasses =
      'inline-flex items-center justify-center font-medium rounded-md ' +
      'transition-shadow duration-fast ease-ui select-none ' +
      'active:translate-y-px ' +
      'disabled:cursor-not-allowed disabled:bg-gray-100 disabled:text-gray-500 ' +
      'disabled:border-gray-300 disabled:shadow-none ' +
      'disabled:hover:translate-y-0 disabled:active:translate-y-0';

    const variantClasses = {
      primary:
        'bg-primary-500/10 text-primary-700 border border-primary-500/80 ' +
        'hover:bg-primary-500/20 hover:border-primary-500 hover:shadow-accent-glow ' +
        'active:bg-primary-500/10',
      solid:
        'bg-primary-600 text-white border border-transparent shadow-level-1 hover:bg-primary-700',
      secondary:
        'bg-gray-100 text-gray-900 border border-gray-300 shadow-level-1 ' +
        'hover:bg-gray-200 hover:border-gray-400 hover:shadow-level-2 ' +
        'active:bg-gray-100 active:shadow-level-1',
      // No border and no shadow at rest: it should be invisible until wanted.
      ghost:
        'bg-transparent text-gray-700 border border-transparent ' +
        'hover:bg-gray-200 hover:text-gray-900',
      danger:
        'bg-transparent text-red-700 border border-red-500/70 ' +
        'hover:bg-red-500/10 hover:border-red-500 hover:text-red-800',
    };

    const sizeClasses = {
      sm: 'px-3 py-1.5 text-sm',
      md: 'px-4 py-2 text-sm',
      lg: 'px-6 py-3 text-base',
    };

    return (
      <button
        ref={ref}
        className={clsx(
          baseClasses,
          variantClasses[variant],
          sizeClasses[size],
          fullWidth && 'w-full',
          className
        )}
        disabled={disabled || loading}
        aria-busy={loading || undefined}
        {...props}
      >
        {loading ? (
          <Loader2 className="w-4 h-4 mr-2 animate-spin" aria-hidden="true" />
        ) : icon ? (
          <span className="mr-2 inline-flex shrink-0" aria-hidden="true">
            {icon}
          </span>
        ) : null}
        {children}
      </button>
    );
  }
);

Button.displayName = 'Button';

export default Button;
