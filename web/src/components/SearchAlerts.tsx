import type { Metadata } from "../types";
import type { SearchErrors } from "../utils/searchView";

type SearchAlertsProps = {
  errors: SearchErrors;
  metadata: Metadata | undefined;
};

export function SearchAlerts({ errors, metadata }: SearchAlertsProps) {
  const { ollamaUnavailable, llmServiceError, combinedError, searchMutationError } =
    errors;

  return (
    <>
      {ollamaUnavailable ? (
        <div className="mt-4">
          <div className="alert alert-warning">
            <div>
              <p className="font-semibold">Ollama unavailable</p>
              <p className="text-sm">
                {searchMutationError instanceof Error
                  ? searchMutationError.message
                  : "The LLM retrieval step could not run."}{" "}
                Start Ollama locally
                {metadata?.ollama_base_url
                  ? ` (${metadata.ollama_base_url})`
                  : ""}{" "}
                and ensure the configured model is pulled, then run the query
                again.
              </p>
            </div>
          </div>
        </div>
      ) : null}

      {llmServiceError ? (
        <div className="mt-4">
          <div className="alert alert-warning">
            <div>
              <p className="font-semibold">LLM unavailable</p>
              <p className="text-sm">{llmServiceError}</p>
            </div>
          </div>
        </div>
      ) : null}

      {combinedError ? (
        <div className="mt-4">
          <div className="alert alert-error">
            <span>{combinedError}</span>
          </div>
        </div>
      ) : null}
    </>
  );
}
