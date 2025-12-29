from google.cloud import bigquery

from app.db import vectorstore, embedding_function

# Retrieve all Cloud Run release notes from BigQuery
client = bigquery.Client()
query = """
SELECT
  CONCAT(FORMAT_DATE("%B %d, %Y", published_at), ": ", description) AS release_note
FROM `bigquery-public-data.google_cloud_release_notes.release_notes`
WHERE product_name= "Cloud Run"
ORDER BY published_at DESC
"""
rows = client.query(query)

print(f"Number of release notes retrieved: {rows.result().total_rows}")

# Clear the existing collection before adding new data
vectorstore.delete_collection()

# Save all release notes into the Cloud SQL database
# Use a generator expression for memory efficiency
texts_generator = (row["release_note"] for row in rows)
ids = vectorstore.add_texts(texts=texts_generator)

print(f"Done saving: {len(ids)} release notes")