VLLM_PORTs=(PORT_1 PORT_2 PORT_3)

for i in "${!VLLM_PORTs[@]}"; do
    port="${VLLM_PORTs[$i]}"
	pids=$(lsof -ti :$port 2>/dev/null)
	kill $pids 2>/dev/null
done

sleep 4

for i in "${!VLLM_PORTs[@]}"; do
    port="${VLLM_PORTs[$i]}"
	remaining=$(lsof -ti :$port 2>/dev/null)
	if [ -n "$remaining" ]; then
		echo "process on port $port failed to terminate."
    else
        echo "process on port $port terminated."
    fi
done