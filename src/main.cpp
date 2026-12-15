#include <iostream>
#include <string>
#include <vector>
#include <fstream>
#include <pqxx/pqxx>
#include <curl/curl.h>
#include "http_utils.h"
#include "llm_utils.h"

int main() {
    curl_global_init(CURL_GLOBAL_DEFAULT);
    CURL *curl = curl_easy_init();
    if (!curl) {
        std::cerr << "Failed to init curl" << std::endl;
        return 1;
    }

    std::cout << "Enter your question: ";
    std::string query;
    std::getline(std::cin, query);

    try {
        std::vector<float> query_embedding = get_query_embedding(curl, query);
        std::string embedding_literal = embedding_to_pgvector_literal(query_embedding);

        pqxx::connection conn(
            "host=localhost port=5432 dbname=ragdb user=postgres password=devpassword"
        );
        pqxx::work txn(conn);

        // Stage 1: cast a wide net with hybrid search.
        auto candidates = hybrid_search(txn, embedding_literal, query, 20);
        txn.commit();

        std::vector<ChunkRef> candidate_chunks;
        std::vector<std::string> candidate_texts;
        for (const auto &row : candidates) {
            candidate_chunks.push_back({row["source"].c_str(), row["section"].c_str(), row["text"].c_str()});
            candidate_texts.push_back(row["text"].c_str());
        }

        // Stage 2: cross-encoder reranks the candidates by true relevance.
        auto reranked = rerank_candidates(curl, query, candidate_texts);

        std::vector<ChunkRef> top_chunks;
        for (size_t i = 0; i < reranked.size() && i < 5; ++i) {
            top_chunks.push_back(candidate_chunks[reranked[i].original_index]);
        }

        std::string prompt = build_prompt(query, top_chunks);

        std::ofstream prompt_out("prompt-debug.txt", std::ios::binary);
        prompt_out << prompt;
        prompt_out.close();

        std::cout << "\nRetrieved " << candidates.size() << " candidates, reranked to top "
                  << top_chunks.size() << ". Calling Gemini...\n";

        std::string answer = call_gemini(curl, prompt);

        std::ofstream answer_out("answer-debug.txt", std::ios::binary);
        answer_out << answer;
        answer_out.close();

        std::cout << "Answer written to answer-debug.txt (" << answer.size() << " chars).\n";

    } catch (const std::exception &e) {
        std::cerr << "Error: " << e.what() << std::endl;
        curl_easy_cleanup(curl);
        curl_global_cleanup();
        return 1;
    }

    curl_easy_cleanup(curl);
    curl_global_cleanup();
    return 0;
}