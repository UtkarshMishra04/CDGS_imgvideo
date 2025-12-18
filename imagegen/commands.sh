PROMPTS=(
    "A beautiful landscape with mountains and a river"
    "A photo of the dolomites with red lava flowing through the valley"
    "A photo of a city skyline at night"
    "A photo of lush forest with a babbling brook"
    "A photo of a forest with a misty fog"
    "A photo of mountain range at twilight"
    "Cartoon panorama of spring summer beautiful nature"
    "A photo of a snowy mountain peak with skiers"
    "Natural landscape in anime style illustration"
    "An illustration of a beach in La La Land style"
    "Skyline of a futuristic city with flying cars"
    "A photo of a rock concert"
    "Silhouette wallpaper of a dreamy scene with shooting stars"
    "A beach with palm trees"
    "A photo of a grassland with animals"
    "A cinematic view of a castle in the sunset"
    "A film photo of a beachside street under the sunset"
    "A photo of a beautiful ocean with coral reef"
    "A photo of a lake under the northern lights"
    "last supper with cute corgis"
)

for seed in 42 84 126 168 210
do
    for PROMPT in "${PROMPTS[@]}"
    do
        for Wr in 9
        do
            sbatch --export=ALL,PROMPT="$PROMPT",mode="noise",num_resamples="1",Wr="$Wr",seed="$seed" slurm.sh
            for U in 10
            do
                for mode in "resample" "pruning"
                do
                    sbatch --export=ALL,PROMPT="$PROMPT",mode="$mode",num_resamples="$U",Wr="$Wr",seed="$seed" slurm.sh
                done
            done
        done
    done
done
