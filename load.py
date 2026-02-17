from Bio import SeqIO

def load_data(fasta_file):

    records = list(SeqIO.parse(fasta_file, "fasta"))
    sequences = [str(r.seq) for r in records]
    metadata = [r.id for r in records]
    
    return metadata, sequences 