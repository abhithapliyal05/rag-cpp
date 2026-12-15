#pragma once

#include <cstdlib>
#include <algorithm>
#include <string>
#include <vector>
#include <stdexcept>
#include <iostream>
#include <curl/curl.h>
#include <nlohmann/json.hpp>

using json = nlohmann::json;

inline size_t write_callback(void *contents, size_t size, size_t nmemb, std::string *out) {
    size_t total = size * nmemb;
    out->append((char *)contents, total);
    return total;
}

// Calls llama-server's embedding endpoint for one string, returns the 384-dim vector.
// Truncates oversized input defensively rather than failing outright -- see Day 5 notes
// on the 512-token context limit of the embedding model.
inline std::vector<float> get_embedding(CURL *curl, const std::string &text, const std::string &prefix = "") {
    std::string input_text = text;
    const size_t max_chars = 1400;
    if (input_text.size() > max_chars) {
        std::cerr << "  [warning] truncating oversized input (" << input_text.size()
                  << " chars -> " << max_chars << ")" << std::endl;
        input_text = input_text.substr(0, max_chars);
    }

    json request_body = {{"input", prefix + input_text}};
    std::string request_str = request_body.dump();

    std::string response_str;
        const char *embed_host = std::getenv("EMBED_SERVER_URL");
    std::string embed_url = embed_host ? std::string(embed_host) + "/v1/embeddings" : "http://localhost:8080/v1/embeddings";
    curl_easy_setopt(curl, CURLOPT_URL, embed_url.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, request_str.c_str());
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_callback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response_str);

    struct curl_slist *headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);

    CURLcode res = curl_easy_perform(curl);
    curl_slist_free_all(headers);

    if (res != CURLE_OK) {
        throw std::runtime_error(std::string("curl error: ") + curl_easy_strerror(res));
    }

    json response_json;
    try {
        response_json = json::parse(response_str);
    } catch (const std::exception &e) {
        std::cerr << "Failed to parse response. Raw response was:\n" << response_str << std::endl;
        throw;
    }

    if (!response_json.contains("data") || !response_json["data"].is_array() || response_json["data"].empty()) {
        std::cerr << "Unexpected response (no embedding data). Raw response was:\n" << response_str << std::endl;
        throw std::runtime_error("llama-server did not return embedding data");
    }

    return response_json["data"][0]["embedding"].get<std::vector<float>>();
}

// bge-small-en-v1.5 was trained to search with this instruction in front of the *question*;
// passages are embedded as plain text. Using it on questions only is what the model card says.
inline const std::string QUERY_PREFIX = "Represent this sentence for searching relevant passages: ";

inline std::vector<float> get_query_embedding(CURL *curl, const std::string &question) {
    return get_embedding(curl, question, QUERY_PREFIX);
}

// pgvector accepts a text literal like "[0.1,0.2,0.3]" for a vector column.
inline std::string embedding_to_pgvector_literal(const std::vector<float> &embedding) {
    std::string s = "[";
    for (size_t i = 0; i < embedding.size(); ++i) {
        if (i > 0) s += ",";
        s += std::to_string(embedding[i]);
    }
    s += "]";
    return s;
}

// Reciprocal Rank Fusion: combines dense vector search and BM25 full-text search
// into a single ranked list. K=60 is the standard RRF damping constant.
inline pqxx::result hybrid_search(pqxx::work &txn, const std::string &embedding_literal,
                                   const std::string &query_text, int top_k) {
    std::string sql = R"(
        WITH dense AS (
            SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <-> $1) AS rank
            FROM chunks
            ORDER BY embedding <-> $1
            LIMIT 20
        ),
        bm25 AS (
                        SELECT id, ROW_NUMBER() OVER (ORDER BY ts_rank(text_search_vector, query) DESC) AS rank
            FROM chunks, (
                SELECT to_tsquery('english', string_agg(word, ' | ')) AS tsq
                FROM regexp_split_to_table(
                    regexp_replace(lower($2), '[^a-z0-9\s]', ' ', 'g'),
                    '\s+'
                ) AS word
                WHERE word <> ''
            ) AS q, LATERAL (SELECT q.tsq AS query) query
            WHERE text_search_vector @@ query.query
            LIMIT 20
        ),
        fused AS (
            SELECT
                COALESCE(dense.id, bm25.id) AS id,
                COALESCE(1.0 / (60 + dense.rank), 0.0) + COALESCE(1.0 / (60 + bm25.rank), 0.0) AS rrf_score
            FROM dense
            FULL OUTER JOIN bm25 ON dense.id = bm25.id
        )
        SELECT c.source, c.section, c.position, c.text, fused.rrf_score
        FROM fused
        JOIN chunks c ON c.id = fused.id
        ORDER BY fused.rrf_score DESC
        LIMIT $3
    )";

    return txn.exec_params(sql, embedding_literal, query_text, top_k);
}

// Dense-only search (no BM25, no fusion) -- the Week 1 baseline, kept for eval comparison.
inline pqxx::result dense_only_search(pqxx::work &txn, const std::string &embedding_literal, int top_k) {
    return txn.exec_params(
        "SELECT source, section, position, text FROM chunks "
        "ORDER BY embedding <-> $1 LIMIT $2",
        embedding_literal, top_k
    );
}

struct RerankedChunk {
    int original_index;
    double score;
};

// Calls the cross-encoder reranker on a small candidate set (~20), returning
// indices into that set sorted by true relevance, most relevant first.
inline std::vector<RerankedChunk> rerank_candidates(CURL *curl, const std::string &query,
                                                      const std::vector<std::string> &documents) {
    json docs_array = json::array();
    for (const auto &d : documents) docs_array.push_back(d);

    json request_body = {
        {"query", query},
        {"documents", docs_array}
    };
    std::string request_str = request_body.dump();

    std::string response_str;
        const char *rerank_host = std::getenv("RERANK_SERVER_URL");
    std::string rerank_url = rerank_host ? std::string(rerank_host) + "/v1/rerank" : "http://localhost:8081/v1/rerank";
    curl_easy_setopt(curl, CURLOPT_URL, rerank_url.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, request_str.c_str());
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_callback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response_str);

    struct curl_slist *headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);

    CURLcode res = curl_easy_perform(curl);
    curl_slist_free_all(headers);

    if (res != CURLE_OK) {
        throw std::runtime_error(std::string("curl error: ") + curl_easy_strerror(res));
    }

    json response_json;
    try {
        response_json = json::parse(response_str);
    } catch (const std::exception &e) {
        std::cerr << "Failed to parse rerank response. Raw response was:\n" << response_str << std::endl;
        throw;
    }

    if (!response_json.contains("results") || !response_json["results"].is_array()) {
        std::cerr << "Unexpected rerank response (no results array). Raw response was:\n" << response_str << std::endl;
        throw std::runtime_error("Reranker did not return a results array");
    }

    std::vector<RerankedChunk> reranked;
    for (const auto &r : response_json["results"]) {
        reranked.push_back({r["index"].get<int>(), r["relevance_score"].get<double>()});
    }

    std::sort(reranked.begin(), reranked.end(),
              [](const RerankedChunk &a, const RerankedChunk &b) { return a.score > b.score; });

    return reranked;
}

inline std::string get_pg_connection_string() {
    const char *conn_str = std::getenv("DATABASE_URL");
    if (conn_str) return std::string(conn_str);
    return "host=localhost port=5432 dbname=ragdb user=postgres password=devpassword";
}