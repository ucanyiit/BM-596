import { ApiError } from "../api";
import type {
  Metadata,
  ReformulatedQueries,
  ResultItem,
  SearchResponse,
} from "../types";

export type LlmRunView = {
  model: string;
  results: ResultItem[];
  durationMs: number | null;
};

export type SearchErrors = {
  bootstrapError: string;
  searchError: string;
  llmServiceError: string;
  ollamaUnavailable: boolean;
  combinedError: string;
  searchMutationError: unknown;
};

export function resolveLlmModels(metadata: Metadata | undefined): string[] {
  const fromApi = metadata?.llm_models?.filter(Boolean) ?? [];
  const unique = [...new Set(fromApi)];
  if (unique.length > 0) {
    return unique;
  }
  return metadata?.llm_model ? [metadata.llm_model] : [];
}

export function buildReformulatedQueries(
  results: SearchResponse | null,
  effectiveQuery: string,
  requestedModels: string[],
): ReformulatedQueries | null {
  if (!results) {
    return null;
  }
  return {
    bm25: results.query || effectiveQuery,
    rocchio: results.rocchio?.reformulated_query ?? null,
    llm: Object.fromEntries(
      (results.llm_runs ?? [])
        .filter((run) => requestedModels.includes(run.model))
        .map((run) => [run.model, run.reformulated_query || null]),
    ),
  };
}

export function resolveRelevantDocnos(
  topicRelevantDocnos: string[] | undefined,
  results: SearchResponse | null,
  selectedTopicId: string,
): Set<string> | undefined {
  if (topicRelevantDocnos?.length) {
    return new Set(topicRelevantDocnos);
  }
  if (
    results?.topic_id &&
    selectedTopicId === results.topic_id &&
    results.relevant_docnos?.length
  ) {
    return new Set(results.relevant_docnos);
  }
  return undefined;
}

export function buildLlmRunsForPanel(
  results: SearchResponse | null,
  requestedModels: string[],
  loading: boolean,
): LlmRunView[] {
  const requested = new Set(requestedModels);
  const fromResults = (results?.llm_runs ?? [])
    .filter((run) => requested.has(run.model))
    .map((run) => ({
      model: run.model,
      results: run.results,
      durationMs: run.duration_ms ?? null,
    }));

  if (!loading) {
    return fromResults;
  }

  return requestedModels.map((model) => {
    const existing = fromResults.find((run) => run.model === model);
    return (
      existing ?? {
        model,
        results: [],
        durationMs: null,
      }
    );
  });
}

export function classifySearchErrors(
  bootstrapErrors: { metadata?: unknown; topics?: unknown },
  searchMutationError: unknown,
  selectedModels: string[],
  providers: Record<string, string> | undefined,
  clientError: string,
): SearchErrors {
  const bootstrapError =
    bootstrapErrors.metadata instanceof Error
      ? bootstrapErrors.metadata.message
      : bootstrapErrors.topics instanceof Error
        ? bootstrapErrors.topics.message
        : "";

  const hasOllamaSelected = selectedModels.some(
    (model) => providers?.[model] === "ollama",
  );
  const llmServiceUnavailable =
    searchMutationError instanceof ApiError &&
    searchMutationError.status === 503;
  const ollamaUnavailable = llmServiceUnavailable && hasOllamaSelected;
  const searchError =
    searchMutationError instanceof Error && !llmServiceUnavailable
      ? searchMutationError.message
      : "";
  const llmServiceError =
    llmServiceUnavailable && !ollamaUnavailable
      ? searchMutationError instanceof Error
        ? searchMutationError.message
        : "The LLM retrieval step could not run."
      : "";

  return {
    bootstrapError,
    searchError,
    llmServiceError,
    ollamaUnavailable,
    combinedError: clientError || bootstrapError || searchError,
    searchMutationError,
  };
}
