import { useMemo, useState, type FormEvent } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";

import {
  fetchMetadata,
  fetchRelevantDocnos,
  fetchTopics,
  runSearch as searchBackend,
} from "../api";
import type { Controls, SearchRequest } from "../types";
import {
  classifySearchErrors,
  resolveLlmModels,
  resolveRelevantDocnos,
} from "../utils/searchView";

const defaultControls: Controls = {
  topK: 10,
  feedbackK: 5,
  llmModels: [],
};

export function useSearchPage() {
  const [selectedTopicId, setSelectedTopicId] = useState("");
  const [query, setQuery] = useState("");
  const [controls, setControls] = useState<Controls>(defaultControls);
  const [error, setError] = useState("");

  const metadataQuery = useQuery({
    queryKey: ["metadata"],
    queryFn: fetchMetadata,
  });

  const topicsQuery = useQuery({
    queryKey: ["topics"],
    queryFn: fetchTopics,
  });

  const relevantDocnosQuery = useQuery({
    queryKey: ["relevant-docnos", selectedTopicId],
    queryFn: () => fetchRelevantDocnos(selectedTopicId),
    enabled: Boolean(selectedTopicId),
  });

  const searchMutation = useMutation({
    mutationFn: searchBackend,
  });

  const topics = topicsQuery.data?.topics ?? [];
  const metadata = metadataQuery.data;
  const llmModelProviders = metadata?.llm_model_providers;

  const selectedTopic = useMemo(
    () => topics.find((topic) => topic.topic_id === selectedTopicId),
    [selectedTopicId, topics],
  );

  const llmModels = useMemo(
    () => resolveLlmModels(metadata),
    [metadata],
  );

  const effectiveQuery = query.trim() || selectedTopic?.title || "";
  const loading = searchMutation.isPending;
  const results = searchMutation.data ?? null;
  const requestedLlmModels = searchMutation.variables?.llmModels ?? [];
  const metadataReady = metadataQuery.isSuccess && Boolean(metadata);

  const errors = classifySearchErrors(
    { metadata: metadataQuery.error, topics: topicsQuery.error },
    searchMutation.error,
    controls.llmModels,
    llmModelProviders,
    error,
  );

  const relevantDocnos = useMemo(
    () =>
      resolveRelevantDocnos(
        relevantDocnosQuery.data?.relevant_docnos,
        results,
        selectedTopicId,
      ),
    [relevantDocnosQuery.data, results, selectedTopicId],
  );

  const buildSearchRequest = (): SearchRequest => ({
    query: effectiveQuery,
    topicId: selectedTopicId || null,
    topK: controls.topK,
    feedbackK: controls.feedbackK,
    llmModels: controls.llmModels,
  });

  const handleTopicChange = (nextTopicId: string) => {
    setSelectedTopicId(nextTopicId);
    const topic = topics.find((item) => item.topic_id === nextTopicId);
    if (topic) {
      setQuery(topic.title);
    }
  };

  const toggleLlmModel = (model: string, checked: boolean) => {
    setControls((current) => {
      if (checked) {
        if (current.llmModels.includes(model)) {
          return current;
        }
        return { ...current, llmModels: [...current.llmModels, model] };
      }
      return {
        ...current,
        llmModels: current.llmModels.filter((item) => item !== model),
      };
    });
  };

  const handleSearchSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!metadataReady) {
      return;
    }
    if (!effectiveQuery) {
      setError("Enter a query or choose a topic.");
      return;
    }
    setError("");
    searchMutation.mutate(buildSearchRequest());
  };

  return {
    metadata,
    metadataReady,
    metadataLoading: metadataQuery.isLoading,
    topics,
    selectedTopicId,
    selectedTopic,
    query,
    setQuery,
    controls,
    setControls,
    toggleLlmModel,
    llmModels,
    llmModelProviders,
    errors,
    search: {
      loading,
      results,
      effectiveQuery,
      handleSubmit: handleSearchSubmit,
    },
    panel: {
      relevantDocnos,
      skeletonRows: controls.topK,
      topicId: selectedTopicId || null,
      requestedLlmModels,
      results,
    },
    handleTopicChange,
  };
}

export type SearchPageState = ReturnType<typeof useSearchPage>;
