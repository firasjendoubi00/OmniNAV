# Contenu mis à jour pour votre fichier : visualizer.py

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms.functional as TF
from pathlib import Path # <--- Assurez-vous que cet import est présent

def plot_all_views_and_features(original_imgs, img_feats, img_metas, level=0, batch_index=0):
    """
    VERSION FINALE : Sauvegarde les images dans un dossier 'visualizations'.
    Affiche les images normalisées (ce que le modèle voit).
    """
    
    def get_max_projection(tensor):
        return tensor.max(dim=0)[0].cpu().detach().numpy()

    try:
        # --- Préparation des données ---
        imgs_to_plot = original_imgs[batch_index]
        feat_lvl = img_feats[level]
        N = imgs_to_plot.shape[1] if imgs_to_plot.dim() == 5 else 6

        # --- Création de la grille de visualisation ---
        fig, axes = plt.subplots(N, 2, figsize=(15, 28))
        fig.suptitle(f'Images Normalisées vs. Feature Maps (Level {level}, Batch {batch_index})', fontsize=16)

        # --- Extraction des métadonnées ---
        metas_for_sample = img_metas[batch_index]
        meta_dict = metas_for_sample[-1] if isinstance(metas_for_sample, list) else metas_for_sample
        list_of_filenames = meta_dict.get('filename', [])

        # --- Boucle sur chaque vue de caméra ---
        for view_idx in range(N):
            # Colonne de gauche
            ax_img = axes[view_idx, 0]
            img_tensor = imgs_to_plot[-1, view_idx]
            img_to_show = img_tensor.cpu().numpy().transpose(1, 2, 0)
            img_to_show = np.clip(img_to_show, 0, 1)
            ax_img.imshow(img_to_show)
            ax_img.axis('off')

            if isinstance(list_of_filenames, list) and view_idx < len(list_of_filenames):
                image_filename = list_of_filenames[view_idx].split('/')[-1]
                ax_img.set_title(image_filename, fontsize=8)
            else:
                ax_img.set_title(f"Caméra {view_idx} (nom manquant)", fontsize=8)

            # Colonne de droite
            ax_feat = axes[view_idx, 1]
            feature_index = (original_imgs.shape[1] * batch_index) + (original_imgs.shape[1] - 1)
            cam_feat = feat_lvl[feature_index, view_idx]
            heatmap = get_max_projection(cam_feat)
            im = ax_feat.imshow(heatmap, cmap='viridis')
            ax_feat.set_title(f"Features", fontsize=10)
            ax_feat.axis('off')
            fig.colorbar(im, ax=ax_feat)

        # --- DÉBUT DE LA MODIFICATION POUR LA SAUVEGARDE ---
        # 1. Définit le dossier de sortie
        output_dir = Path("./visualizations")
        
        # 2. Crée le dossier s'il n'existe pas
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 3. Construit le chemin complet du fichier
        file_name = f'visualization_batch{batch_index}_level{level}.png'
        save_path = output_dir / file_name
        # --- FIN DE LA MODIFICATION POUR LA SAUVEGARDE ---
        
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(save_path)
        plt.close(fig)
        print(f"Figure de visualisation sauvegardée dans : {save_path}")

    except Exception as e:
        print(f"ERREUR CRITIQUE PENDANT LA VISUALISATION : {e}")
def plot_bev_features(bev_embed, bev_h, bev_w, step_index, num_channels=20):
    """
    Affiche et enregistre les premiers 'num_channels' de la feature map BEV.
    """
    try:
        # --- Préparation du tenseur BEV ---
        # Le tenseur BEV peut avoir différentes formes, on le met au format (B, C, H, W)
        if bev_embed.dim() == 3 and bev_embed.shape[0] == bev_h * bev_w:
            # Shape (H*W, B, C) -> (B, C, H, W)
            HW, B, C = bev_embed.shape
            bev_embed_reshaped = bev_embed.permute(1, 2, 0).reshape(B, C, bev_h, bev_w)
        elif bev_embed.dim() == 2 and bev_embed.shape[0] == bev_h * bev_w:
            # Shape (H*W, C) -> (1, C, H, W)
            HW, C = bev_embed.shape
            bev_embed_reshaped = bev_embed.permute(1, 0).reshape(1, C, bev_h, bev_w)
        elif bev_embed.dim() == 4:
            bev_embed_reshaped = bev_embed
        else:
            print(f"[ERREUR VISU] Forme de BEV non supportée: {bev_embed.shape}")
            return

        B, C, H, W = bev_embed_reshaped.shape
        channels_to_plot = min(C, num_channels)

        # --- Création de la grille ---
        cols = min(10, channels_to_plot)
        rows = (channels_to_plot + cols - 1) // cols
        fig, axs = plt.subplots(rows, cols, figsize=(2.5 * cols, 2.5 * rows), squeeze=False)
        fig.suptitle(f'BEV Feature Map - Step {step_index}', fontsize=16)

        np_feat = bev_embed_reshaped[0].detach().cpu().numpy() # On visualise le premier élément du batch

        # --- Affichage de chaque canal ---
        axs = axs.flatten()
        for i in range(channels_to_plot):
            axs[i].imshow(np_feat[i], cmap='viridis')
            axs[i].set_title(f'Channel {i}', fontsize=8)
            axs[i].axis('off')

        # Cache les axes non utilisés
        for j in range(channels_to_plot, len(axs)):
            axs[j].axis('off')

        # --- Sauvegarde ---
        output_dir = Path("./visualizations")
        output_dir.mkdir(parents=True, exist_ok=True)
        file_name = f'bev_features_step{step_index}.png'
        save_path = output_dir / file_name

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(save_path, dpi=150)
        plt.close(fig)
        print(f"Figure des features BEV sauvegardée dans : {save_path}")

    except Exception as e:
        print(f"ERREUR LORS DE LA VISUALISATION BEV : {e}")