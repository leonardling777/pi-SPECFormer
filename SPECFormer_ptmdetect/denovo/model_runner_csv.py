"""Training and testing functionality for the de novo peptide sequencing
model."""
import glob
import logging
import os
import torch
from torch.utils.data import DataLoader
from typing import Any, Dict, Iterable, List
import pytorch_lightning as pl
from pytorch_lightning.strategies import DDPStrategy
from denovo.model import Spec2Pep
from datasets import load_dataset
import json
import numpy as np

logger = logging.getLogger("casanovo")

class mydata(torch.utils.data.Dataset):
    def __init__(self, filelist):
        self.mydata = load_dataset("csv", data_files=filelist, split='train', sep=";",
                                   cache_dir="/userhome/cache/huggingface/datasets")

    def __getitem__(self, index):
        info = self.mydata[index]
        spec = torch.Tensor(np.array(json.loads(info['spectra'])).reshape(-1, 2))
        label = 1 if info["label"] == "Y" else 0
        return spec, label

    def __len__(self):
        return len(self.mydata)


def prepare_batch(batch):
    spec, label = list(zip(*batch))
    spec = torch.nn.utils.rnn.pad_sequence(spec, batch_first=True)
    return (spec, torch.Tensor(np.array(label)).long())


def train(
        peak_path: str,
        peak_path_val: str,
        model_filename: str,
        config: Dict[str, Any],
) -> None:
    """
    Train a Casanovo model.

    The model can be trained from scratch or by continuing training an existing
    model.

    Parameters
    ----------
    peak_path : str
        The path with peak files to be used as training data.
    peak_path_val : str
        The path with peak files to be used as validation data.
    model_filename : str
        The file name of the model weights (.ckpt file).
    config : Dict[str, Any]
        The configuration options.
    """
    # Read the MS/MS spectra to use for training and validation.
    train_dataset = mydata([peak_path])

    train_loader = DataLoader(dataset=train_dataset, batch_size=config["train_batch_size"], shuffle=True,
                              collate_fn=prepare_batch, drop_last=True, num_workers=8)

    test_dataset = mydata([peak_path_val])

    val_loader = DataLoader(dataset=test_dataset, batch_size=config["predict_batch_size"], shuffle=True,
                              collate_fn=prepare_batch, num_workers=8)

    # Initialize the model.
    model_params = dict(
        dim_model=config["dim_model"],
        n_head=config["n_head"],
        dim_feedforward=config["dim_feedforward"],
        n_layers=config["n_layers"],
        dropout=config["dropout"],
        dim_intensity=config["dim_intensity"],
        custom_encoder=config["custom_encoder"],
        max_length=config["max_length"],
        residues=config["residues"],
        max_charge=config["max_charge"],
        precursor_mass_tol=config["precursor_mass_tol"],
        isotope_error_range=config["isotope_error_range"],
        n_log=config["n_log"],
        config=config,
        tb_summarywriter=config["tb_summarywriter"],
        warmup_iters=config["warmup_iters"],
        max_iters=config["max_iters"],
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    if config["train_from_scratch"]:
        model = Spec2Pep(**model_params)
    else:
        if not os.path.isfile(model_filename):
            logger.error(
                "Could not find the model weights at file %s to continue "
                "training",
                model_filename,
            )
            raise FileNotFoundError(
                "Could not find the model weights to continue training"
            )
        model = Spec2Pep(**model_params)
        model = model.load_from_checkpoint(model_filename, **model_params)
    # Create the Trainer object and (optionally) a checkpoint callback to
    # periodically save the model.
    if config["save_model"]:
        callbacks = [
            pl.callbacks.ModelCheckpoint(
                dirpath=config["model_save_folder_path"],
                save_top_k=-1,
                save_weights_only=config["save_weights_only"],
                every_n_train_steps=config["every_n_train_steps"],
            )
        ]
    else:
        callbacks = None
    trainer = pl.Trainer(
        accelerator="auto",
        auto_select_gpus=True,
        # gpus=config["gpu"],
        callbacks=callbacks,
        # devices=-1,
        logger=config["logger"],
        max_epochs=config["max_epochs"],
        num_sanity_val_steps=config["num_sanity_val_steps"],
        strategy=DDPStrategy(find_unused_parameters=False, static_graph=True),
    )
    # Train the model.
    trainer.fit(
        model, train_loader, val_loader)


def _get_peak_filenames(
        path: str, supported_ext: Iterable[str] = (".mgf",)
) -> List[str]:
    """
    Get all matching peak file names from the path pattern.

    Performs cross-platform path expansion akin to the Unix shell (glob, expand
    user, expand vars).

    Parameters
    ----------
    path : str
        The path pattern.
    supported_ext : Iterable[str]
        Extensions of supported peak file formats. Default: MGF.

    Returns
    -------
    List[str]
        The peak file names matching the path pattern.
    """
    path = os.path.expanduser(path)
    path = os.path.expandvars(path)
    return [
        fn
        for fn in glob.glob(path, recursive=True)
        if os.path.splitext(fn.lower())[1] in supported_ext
    ]
