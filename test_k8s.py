from semantic_kv import DistributedSemanticKV
import time

# Connect to all 3 nodes via their port-forwarded addresses
# We increase search_timeout because running 3 ML models concurrently on a local CPU takes a bit longer than 5 seconds
kv = DistributedSemanticKV([
    "grpc://localhost:8815",
    "grpc://localhost:8816",
    "grpc://localhost:8817",
], search_timeout=30.0) 

print("Connecting to Semantic KV Cluster...")
print(kv.cluster_stats())

# Store some data
print("\nStoring documents...")
# Important: Put the descriptive text as the KEY, because the cache embeds the KEY!
kv.put_string("Kubernetes is a container orchestration system", "doc:1")
kv.put_string("Docker is used to containerize applications", "doc:2")
kv.put_string("Machine learning is the study of computer algorithms", "doc:3")

# Wait a brief moment for async replication between pods
time.sleep(5)

# Perform a semantic search
print("\nSearching for 'container technology':")
# Since we are using sentence-transformers, we don't need threshold=0.0 anymore!
results = kv.search("container technology", top_k=2, threshold=0.0)

for key, value, similarity, node in results:
    print(f"[{node}] {key} ({similarity:.2f}): {value}")

kv.close()
