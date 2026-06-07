import { formatLlmModelOption } from "../utils/formatters";

type LlmModelPickerProps = {
  loading: boolean;
  models: string[];
  selectedModels: string[];
  providers: Record<string, string> | undefined;
  onToggle: (model: string, checked: boolean) => void;
};

export function LlmModelPicker({
  loading,
  models,
  selectedModels,
  providers,
  onToggle,
}: LlmModelPickerProps) {
  return (
    <fieldset className="flex flex-row items-start gap-4 py-2">
      <span className="label-text w-44 shrink-0 pt-1 font-medium">
        LLM models
      </span>
      <div className="min-w-0 flex-1">
        {loading ? (
          <p className="text-sm opacity-70">Loading models…</p>
        ) : models.length === 0 ? (
          <p className="text-sm opacity-70">No LLM configured</p>
        ) : (
          <div className="flex flex-nowrap items-center gap-1.5 overflow-x-auto pb-0.5">
            {models.map((model) => {
              const checked = selectedModels.includes(model);
              return (
                <label
                  key={model}
                  className="label h-auto min-h-0 shrink-0 cursor-pointer justify-start gap-1 rounded-md border border-base-300 bg-base-200/30 px-2 py-1 text-sm"
                >
                  <input
                    type="checkbox"
                    className="checkbox checkbox-sm"
                    checked={checked}
                    onChange={(event) => onToggle(model, event.target.checked)}
                  />
                  <span className="label-text whitespace-nowrap text-sm">
                    {formatLlmModelOption(model, providers)}
                  </span>
                </label>
              );
            })}
          </div>
        )}
      </div>
    </fieldset>
  );
}
