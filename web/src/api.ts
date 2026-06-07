import type { Metadata, SearchRequest, SearchResponse, Topic } from "./types";

export class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function fetchJson<T>(url: string, fallbackError: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) {
    const payload = (await response.json()) as { error?: string };
    throw new ApiError(payload.error || fallbackError, response.status);
  }

  return (await response.json()) as T;
}

export async function fetchMetadata(): Promise<Metadata> {
  return fetchJson<Metadata>("/api/metadata", "Failed to load metadata.");
}

export async function fetchTopics(): Promise<{ topics: Topic[] }> {
  return fetchJson<{ topics: Topic[] }>(
    "/api/topics",
    "Failed to load topics.",
  );
}

export async function fetchRelevantDocnos(
  topicId: string,
): Promise<{ topic_id: string; relevant_docnos: string[] }> {
  const params = new URLSearchParams({ topic_id: topicId });
  return fetchJson<{ topic_id: string; relevant_docnos: string[] }>(
    `/api/relevant-docnos?${params.toString()}`,
    "Failed to load relevance judgments.",
  );
}

export async function runSearch(
  request: SearchRequest,
): Promise<SearchResponse> {
  const params = new URLSearchParams({
    query: request.query,
    top_k: String(request.topK),
    feedback_k: String(request.feedbackK),
  });

  if (request.topicId) {
    params.set("topic_id", request.topicId);
  }

  for (const model of request.llmModels) {
    params.append("llm_model", model);
  }

  return fetchJson<SearchResponse>(
    `/api/search?${params.toString()}`,
    "Search failed.",
  );
}
