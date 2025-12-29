import obonet
import networkx as nx
import pandas as pd
import pickle

# Configuration
OBO_PATH = 'Train/go-basic.obo'
SAVE_PATH = 'processed_ontology.pkl'

def process_ontology():
    print(f"Loading Ontology from {OBO_PATH}...")
    graph = obonet.read_obo(OBO_PATH)
    
    # Define sub-ontologies roots
    roots = {
        'MF': 'GO:0003674', # Molecular Function
        'BP': 'GO:0008150', # Biological Process
        'CC': 'GO:0005575'  # Cellular Component
    }
    
    # Map every term to its namespace (MF, BP, or CC)
    term_to_namespace = {}
    valid_terms = set()
    
    # We only care about terms reachable from the 3 roots
    # Note: edges in OBO go Child -> Parent (is_a). 
    # NetworkX treats them as directed edges. 
    # descendants() in nx with OBO direction means "ancestors" biologically.
    
    print("Mapping terms to namespaces...")
    for node, data in graph.nodes(data=True):
        namespace = data.get('namespace')
        if namespace == 'molecular_function':
            term_to_namespace[node] = 'MF'
        elif namespace == 'biological_process':
            term_to_namespace[node] = 'BP'
        elif namespace == 'cellular_component':
            term_to_namespace[node] = 'CC'
            
    # Create Integer Mappings
    terms_dict = {
        'MF': [n for n, ns in term_to_namespace.items() if ns == 'MF'],
        'BP': [n for n, ns in term_to_namespace.items() if ns == 'BP'],
        'CC': [n for n, ns in term_to_namespace.items() if ns == 'CC']
    }
    
    # Create term -> integer index maps
    term_to_idx = {}
    for ns in ['MF', 'BP', 'CC']:
        # Sort to ensure reproducibility
        sorted_terms = sorted(terms_dict[ns])
        term_to_idx[ns] = {term: i for i, term in enumerate(sorted_terms)}
        print(f"Namespace {ns}: {len(sorted_terms)} terms")

    # Precompute Ancestors (Propagation Rule)
    # If a protein has term X, it implicitly has all parents of X.
    # In networkx OBO graph: edge is Child -> Parent.
    print("Precomputing ancestors for propagation...")
    term_ancestors = {}
    for node in graph.nodes():
        # nx.descendants on this graph gives parents/ancestors
        ancestors = nx.descendants(graph, node) | {node}
        term_ancestors[node] = ancestors

    # Save everything
    data = {
        'term_to_idx': term_to_idx,
        'term_ancestors': term_ancestors,
        'graph': graph
    }
    
    with open(SAVE_PATH, 'wb') as f:
        pickle.dump(data, f)
    print(f"Ontology processed and saved to {SAVE_PATH}")

if __name__ == "__main__":
    process_ontology()