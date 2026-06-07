import { type MouseEvent, type ReactNode, useEffect, useRef } from "react";

type ModalShellProps = {
  open: boolean;
  onClose: () => void;
  title: string;
  subtitle?: string;
  boxClassName?: string;
  children: ReactNode;
};

export function ModalShell({
  open,
  onClose,
  title,
  subtitle,
  boxClassName = "max-w-md",
  children,
}: ModalShellProps) {
  const closeButtonRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) {
      return;
    }

    closeButtonRef.current?.focus();

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onClose();
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose, open]);

  if (!open) {
    return null;
  }

  const handleOverlayClick = (event: MouseEvent<HTMLDialogElement>) => {
    if ((event.target as Element).closest(".modal-box")) {
      return;
    }
    onClose();
  };

  return (
    <dialog className="modal modal-open" onClick={handleOverlayClick}>
      <div className={`modal-box ${boxClassName}`}>
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            {subtitle ? (
              <p className="text-xs font-semibold uppercase tracking-widest opacity-70">
                {subtitle}
              </p>
            ) : null}
            <h3 className="text-lg font-semibold break-words">{title}</h3>
          </div>
          <button
            ref={closeButtonRef}
            type="button"
            className="btn btn-sm btn-circle btn-ghost"
            aria-label="Close"
            onClick={onClose}
          >
            ✕
          </button>
        </div>
        {children}
      </div>
      <form method="dialog" className="modal-backdrop">
        <button
          type="button"
          className="h-full min-h-full w-full cursor-default"
          aria-label="Close"
          onClick={onClose}
        >
          <span className="sr-only">Close</span>
        </button>
      </form>
    </dialog>
  );
}
