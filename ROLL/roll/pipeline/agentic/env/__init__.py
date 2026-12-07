import gem

from roll.utils.logging import get_logger
logger = get_logger()

# validate
gem.register("tombench", entry_point="roll.pipeline.agentic.env.tombench:ToMBenchEnv")
gem.register("socialiqa", entry_point="roll.pipeline.agentic.env.socialiqa:SocialIQAEnv")

# rule
gem.register("frozen_lake", entry_point="roll.pipeline.agentic.env.frozen_lake.env:FrozenLakeEnv")
gem.register("guess_the_number", entry_point="roll.pipeline.agentic.env.guess_the_number.env:GuessTheNumberEnv")
gem.register("sokoban", entry_point="roll.pipeline.agentic.env.sokoban.env:SokobanEnv")

# random
gem.register("persuasion_auction_random", entry_point="roll.pipeline.agentic.env.persuasion_auction_random:PersuasionAuctionRandomEnv")
gem.register("negotiation_grid_random", entry_point="roll.pipeline.agentic.env.negotiation_grid_random:NegotiationGridRandomEnv")
gem.register("trust_persuade_random", entry_point="roll.pipeline.agentic.env.trust_persuade_random:TrustPersuadeGameRandomEnv")

# single
gem.register("conclave", entry_point="roll.pipeline.agentic.env.conclave.env:ConclaveEnv")

# bluff
gem.register("cheap_talk_bargaining", entry_point="roll.pipeline.agentic.env.cheap_talk_bargaining.env:CheapTalkBargainingEnv")
gem.register("sealed_bid_auction_bluff", entry_point="roll.pipeline.agentic.env.sealed_bid_auction_bluff.env:SealedBidAuctionBluffEnv")
gem.register("buyer_seller", entry_point="roll.pipeline.agentic.env.buyer_seller.env:BuyerSellerEnv")

# cooperation
gem.register("bridge_builders", entry_point="roll.pipeline.agentic.env.bridge_builders.env:BridgeBuilders")
gem.register("generals_schedule", entry_point="roll.pipeline.agentic.env.generals_schedule:TwoGeneralsScheduleEnv")
gem.register("machine_calibration", entry_point="roll.pipeline.agentic.env.machine_calibration:MachineCalibrationEnv")
gem.register("taboo", entry_point="roll.pipeline.agentic.env.taboo:TabooEnv")

# persuade
gem.register("persuasion_auction", entry_point="roll.pipeline.agentic.env.persuasion_auction:PersuasionAuctionEnv")
gem.register("negotiation_grid", entry_point="roll.pipeline.agentic.env.negotiation_grid:NegotiationGridEnv")
gem.register("trust_persuade", entry_point="roll.pipeline.agentic.env.trust_persuade:TrustPersuadeGameEnv")