export type Topic = {
  topic_id: string;
  title: string;
  desc: string;
  narr: string;
};

export type Metadata = {
  document_count: number;
  average_document_length: number;
  topics_count: number;
  llm_provider?: string;
  llm_model?: string;
  llm_models?: string[];
  llm_model_providers?: Record<string, string>;
  ollama_base_url?: string;
};

export type ReformulatedQueries = {
  bm25: string | null;
  rocchio: string | null;
  llm: Record<string, string | null>;
};

export type ResultItem = {
  docno: string;
  rank: number;
  score: number;
  title: string;
  summary: string;
  head: string;
  text: string;
};

export type DocumentDetail = {
  docno: string;
  title: string;
  head: string;
  text: string;
};

export type LlmRun = {
  model: string;
  reformulated_query: string;
  duration_ms: number;
  results: ResultItem[];
};

export type SearchResponse = {
  query: string;
  topic_id: string | null;
  relevant_docnos?: string[];
  bm25?: {
    duration_ms: number;
    results: ResultItem[];
  };
  rocchio?: {
    reformulated_query: string;
    duration_ms: number;
    results: ResultItem[];
  };
  llm_runs?: LlmRun[];
};

export type Controls = {
  topK: number;
  feedbackK: number;
  llmModels: string[];
};

export type SearchRequest = {
  query: string;
  topicId: string | null;
  topK: number;
  feedbackK: number;
  llmModels: string[];
};
