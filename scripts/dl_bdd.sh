source "$(dirname "$0")/env.sh"
mkdir -p "${OVD_SCRATCH:-/scratch/$USER/ovd}/data/bdd100k" && cd "${OVD_SCRATCH:-/scratch/$USER/ovd}/data/bdd100k"
hf download Xing1210/bdd100k bdd100k_images_100k.zip --repo-type dataset --local-dir . && sha256sum bdd100k_images_100k.zip && unzip -l bdd100k_images_100k.zip | head -20 && unzip -l bdd100k_images_100k.zip | tail -2
echo DL_DONE
