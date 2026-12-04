source "$(dirname "$0")/env.sh"
mkdir -p "${OVD_SCRATCH:-/scratch/$USER/ovd}/data/coda" && cd "${OVD_SCRATCH:-/scratch/$USER/ovd}/data/coda"
gdown 12JxBdidDFppFMg8mJXsOCpxfotSGRDyO -O CODA2022-val.zip --continue; echo "gdown exit=$?"
ls -la
