#include <iostream>
#include <string>
#include <vector>
#include <pqxx/pqxx>
#include <curl/curl.h>
#include "http_utils.h"

int main() {
    curl_global_init(CURL_GLOBAL_DEFAULT);
    CURL *curl = curl_easy_init();
    if (!curl) {
        std::cerr << "Failed to init curl" << std::endl;
        return 1;
    }

    try {
        pqxx::connection conn(
            "host=localhost port=5432 dbname=ragdb user=postgres password=devpassword"
        );

        pqxx::work read_txn(conn);
        auto rows = read_txn.exec("SELECT id, text FROM chunks WHERE embedding IS NULL ORDER BY id");
        read_txn.commit();

        std::cout << "Found " << rows.size() << " chunks needing embeddings." << std::endl;

        int done = 0;
        for (const auto &row : rows) {
            int id = row["id"].as<int>();
            std::string text = row["text"].c_str();

            std::vector<float> embedding;
            try {
                embedding = get_embedding(curl, text);
            } catch (const std::exception &e) {
                std::cerr << "Failed on chunk id=" << id << ", text length=" << text.size() << " chars" << std::endl;
                throw;
            }
            std::string literal = embedding_to_pgvector_literal(embedding);

            pqxx::work write_txn(conn);
            write_txn.exec_params(
                "UPDATE chunks SET embedding = $1 WHERE id = $2",
                literal, id
            );
            write_txn.commit();

            done++;
            if (done % 25 == 0 || done == (int)rows.size()) {
                std::cout << "  embedded " << done << " / " << rows.size() << std::endl;
            }
        }

        std::cout << "Done. " << done << " chunks embedded." << std::endl;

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