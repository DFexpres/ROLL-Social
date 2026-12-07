VLLM_PORTs=(PORT_1 PORT_2 PORT_3)

for i in "${!VLLM_PORTs[@]}"; do
    port="${VLLM_PORTs[$i]}"
	echo -e "\nport $port running model: "
	curl http://localhost:$port/v1/models
	echo -e "\n"
done