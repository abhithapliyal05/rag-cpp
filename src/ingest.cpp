#include <iostream>
#include <vector>
#include <string>
#include <pqxx/pqxx>
#include "chunking.h"

int main() {
    std::vector<std::string> sources = {"mapreduce", "gfs", "dynamo", "raft"};

    try {
        pqxx::connection conn(
            "host=localhost port=5432 dbname=ragdb user=postgres password=devpassword"
        );
        pqxx::work txn(conn);

        txn.exec("TRUNCATE TABLE chunks RESTART IDENTITY");

        int total_inserted = 0;

        for (const auto &source : sources) {
            std::cout << "Processing " << source << "..." << std::endl;

            std::string cmd = "pdftotext corpus\\" + source + ".pdf -";
            std::string text = run_command(cmd);

            auto chunks = chunk_text(text, source);

            for (const auto &c : chunks) {
                txn.exec_params(
                    "INSERT INTO chunks (source, section, position, text) VALUES ($1, $2, $3, $4)",
                    c.source, c.section, c.position, c.text
                );
            }

            std::cout << "  -> inserted " << chunks.size() << " chunks" << std::endl;
            total_inserted += (int)chunks.size();
        }

        txn.commit();
        std::cout << "Done. " << total_inserted << " chunks inserted into Postgres." << std::endl;

    } catch (const std::exception &e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}