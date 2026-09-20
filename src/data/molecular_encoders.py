"""
Molecular Encoder Adapters
==========================

Unified interface for molecular encoding models (CDDD, fingerprints, etc.).

This module provides a plugin-style architecture so that new molecular encoders
can be added without modifying the training or evaluation code.

Usage:
    from src.data.molecular_encoders import CDDDMolecularEncoder

    encoder = CDDDMolecularEncoder(model_dir='./data/cddd-checkpoints', device='cpu')
    embeddings = encoder.encode(['CCO', 'c1ccccc1'])
    # embeddings: np.ndarray, shape (2, 512), dtype float32
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Union

import numpy as np


class BaseMolecularEncoder(ABC):
    """Base class for molecular encoders."""

    @property
    @abstractmethod
    def output_dim(self) -> int:
        """Return the output dimension of the encoder."""
        pass

    @abstractmethod
    def encode(self, smiles_list: List[str]) -> np.ndarray:
        """Encode a list of SMILES strings to vectors.

        Args:
            smiles_list: List of SMILES strings

        Returns:
            numpy array of shape (len(smiles_list), output_dim), dtype float32
        """
        pass

    def encode_single(self, smiles: str) -> np.ndarray:
        """Encode a single SMILES string.

        Args:
            smiles: SMILES string

        Returns:
            numpy array of shape (output_dim,), dtype float32
        """
        return self.encode([smiles])[0]


class CDDDMolecularEncoder(BaseMolecularEncoder):
    """CDDD (Continuous Data-Driven Descriptor) encoder adapter.

    CDDD accepts canonical SMILES without chirality information.
    The model weights are expected at ``model_dir/pytorch_weights.npz``
    (converted from the original TensorFlow checkpoint).

    Reference:
        https://github.com/jrwnter/cddd
    """

    def __init__(
        self,
        model_dir: Union[str, Path] = './data/cddd-checkpoints',
        device: str = 'cpu',
    ):
        """
        Args:
            model_dir: Directory containing CDDD model weights.
            device: 'cpu' or 'cuda'.
        """
        super().__init__()
        self.model_dir = Path(model_dir)
        self.device = device

        # Lazy import so that the module can be imported even when cddd
        # is not installed (e.g. in environments that only need the base class).
        from cddd.inference import InferenceModel

        self._model = InferenceModel(
            model_dir=str(self.model_dir),
            device=device,
        )

    @property
    def output_dim(self) -> int:
        return 512

    def encode(self, smiles_list: List[str]) -> np.ndarray:
        """Encode SMILES strings to 512-dim vectors.

        Args:
            smiles_list: List of canonical SMILES (no chirality).

        Returns:
            Array of shape (N, 512), float32.
        """
        if not smiles_list:
            return np.zeros((0, self.output_dim), dtype=np.float32)

        # cddd.inference returns a numpy array already
        embeddings = self._model.seq_to_emb(smiles_list)
        return np.array(embeddings, dtype=np.float32)


def canonicalize_smiles(smiles: str, remove_chirality: bool = True) -> Union[str, None]:
    """Canonicalize a SMILES string using RDKit.

    Args:
        smiles: Input SMILES string.
        remove_chirality: If True, remove stereochemistry information
            (required by CDDD).

    Returns:
        Canonical SMILES string, or None if the input is invalid.
    """
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        canonical = Chem.MolToSmiles(
            mol,
            isomericSmiles=not remove_chirality,
            canonical=True,
        )
        return canonical
    except Exception:
        return None
