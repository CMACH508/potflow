import torch
import esm
from models_con.pep_dataloader import PepDataset
from potflow.modules.protein.constants import AA
from potflow.utils.misc import load_config
from tqdm.auto import tqdm
config,cfg_name = load_config('./configs/learn_angle.yaml')

# Load ESM-2 model
model, alphabet = esm.pretrained.esm2_t36_3B_UR50D()
# model, alphabet = esm.pretrained.esm2_t48_15B_UR50D()

batch_converter = alphabet.get_batch_converter()
model.eval()  # disables dropout for deterministic results
model.to('cuda:1')
dataset = PepDataset(structure_dir = config.dataset.train.structure_dir, dataset_dir = config.dataset.train.dataset_dir,
                                        name = config.dataset.train.name, transform=None, reset=config.dataset.train.reset)

all_data = []
for data in dataset:
    all_data.append((data['id'], ''.join([AA._idx2aa(i.item()) for i in data['aa'][~data['generate_mask']]])))
    if len(all_data) >= 32:
        pass

# 使用列表推导式，每8个元素形成一个新的子列表
chunks = [all_data[i:i + 8] for i in range(0, len(all_data), 8)]

sequence_representations = []

for data in tqdm(chunks):
    # Prepare data (first 2 sequences from ESMStructuralSplitDataset superfamily / 4)
    batch_labels, batch_strs, batch_tokens = batch_converter(data)
    batch_lens = (batch_tokens != alphabet.padding_idx).sum(1)

    batch_tokens = batch_tokens.to('cuda:1')
    # Extract per-residue representations (on CPU)
    with torch.no_grad():
        results = model(batch_tokens, repr_layers=[36], return_contacts=False)
    token_representations = results["representations"][36]

    # Generate per-sequence representations via averaging
    # NOTE: token 0 is always a beginning-of-sequence token, so the first residue is token 1.
    for i, tokens_len in enumerate(batch_lens):
        sequence_representations.append((batch_labels[i],token_representations[i, 1 : tokens_len - 1].cpu()))

torch.save(sequence_representations, 'aa_representations.pt')