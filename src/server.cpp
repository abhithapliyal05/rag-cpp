#include <iostream>
#include <string>
#include <vector>
#include <pqxx/pqxx>
#include <curl/curl.h>
#include <httplib.h>
#include "http_utils.h"
#include "llm_utils.h"
#include "chunking.h"

int main() {
    curl_global_init(CURL_GLOBAL_DEFAULT);

    httplib::Server svr;

    svr.Get("/health", [](const httplib::Request &, httplib::Response &res) {
        res.set_content(R"({"status":"ok"})", "application/json");
    });

    svr.Post("/ingest", [](const httplib::Request &req, httplib::Response &res) {
        CURL *curl = curl_easy_init();
        if (!curl) {
            res.status = 500;
            res.set_content(R"({"error":"failed to init curl"})", "application/json");
            return;
        }

        try {
            json body = json::parse(req.body);
            std::string source = body.at("source").get<std::string>();

            std::string cmd = "pdftotext corpus/" + source + ".pdf -";
            std::string text = run_command(cmd);
            if (text.empty()) {
                throw std::runtime_error("pdftotext produced no text -- check corpus/" + source + ".pdf exists");
            }

            auto chunks = chunk_text(text, source);

            pqxx::connection conn(get_pg_connection_string());
            pqxx::work txn(conn);

            txn.exec_params("DELETE FROM chunks WHERE source = $1", source);

            for (const auto &c : chunks) {
                auto row = txn.exec_params(
                    "INSERT INTO chunks (source, section, position, text) VALUES ($1, $2, $3, $4) RETURNING id",
                    c.source, c.section, c.position, c.text
                );
                int id = row[0]["id"].as<int>();

                std::vector<float> embedding = get_embedding(curl, c.text);
                std::string literal = embedding_to_pgvector_literal(embedding);
                txn.exec_params("UPDATE chunks SET embedding = $1 WHERE id = $2", literal, id);
            }

            txn.commit();

            json response = {{"source", source}, {"chunks_inserted", chunks.size()}};
            res.set_content(response.dump(), "application/json");

        } catch (const std::exception &e) {
            res.status = 400;
            json err = {{"error", e.what()}};
            res.set_content(err.dump(), "application/json");
        }

        curl_easy_cleanup(curl);
    });

    svr.Post("/query", [](const httplib::Request &req, httplib::Response &res) {
        CURL *curl = curl_easy_init();
        if (!curl) {
            res.status = 500;
            res.set_content(R"({"error":"failed to init curl"})", "application/json");
            return;
        }

        try {
            json body = json::parse(req.body);
            std::string question = body.at("question").get<std::string>();

            std::vector<float> query_embedding = get_query_embedding(curl, question);
            std::string embedding_literal = embedding_to_pgvector_literal(query_embedding);

            pqxx::connection conn(get_pg_connection_string());
            pqxx::work txn(conn);
            auto candidates = hybrid_search(txn, embedding_literal, question, 20);
            txn.commit();

            std::vector<ChunkRef> candidate_chunks;
            std::vector<std::string> candidate_texts;
            for (const auto &row : candidates) {
                candidate_chunks.push_back({row["source"].c_str(), row["section"].c_str(), row["text"].c_str()});
                candidate_texts.push_back(row["text"].c_str());
            }

            auto reranked = rerank_candidates(curl, question, candidate_texts);

            std::vector<ChunkRef> top_chunks;
            json citations = json::array();
            for (size_t i = 0; i < reranked.size() && i < 5; ++i) {
                const auto &c = candidate_chunks[reranked[i].original_index];
                top_chunks.push_back(c);
                citations.push_back({{"source", c.source}, {"section", c.section}});
            }

            std::string prompt = build_prompt(question, top_chunks);
            std::string answer = call_gemini(curl, prompt);

            json response = {{"answer", answer}, {"citations", citations}};
            res.set_content(response.dump(), "application/json");

        } catch (const std::exception &e) {
            res.status = 400;
            json err = {{"error", e.what()}};
            res.set_content(err.dump(), "application/json");
        }

        curl_easy_cleanup(curl);
    });

    std::cout << "Listening on http://localhost:8090" << std::endl;
    svr.listen("0.0.0.0", 8090);

    curl_global_cleanup();
    return 0;
}