from run_competition_chameleon import Competition_Chameleon
from run_competition_undercover import Competition_Under_Cover
from run_competition_airportfee import Competition_Airportfee
from run_competition_prisoner import Competition_Prisoner
from run_competition_public_good import Competition_Public_Good

import openai

import time
import copy
import os
print(os.getpid())

import argparse

parser = argparse.ArgumentParser(description='Run benchmark with a specific model.')
parser.add_argument('--result_dir', type=str, help='direction of result')
parser.add_argument('--test_model', type=str, help='The name of the model to test')
parser.add_argument('--base_model', type=str, help='The name of the model as opponent')
args = parser.parse_args()

current_file = os.path.abspath(__file__)

current_dir = os.path.dirname(current_file)

utils_dir = os.path.join(current_dir, 'utils')


config_dir= os.path.join(current_dir, 'config_templates')

print(config_dir)
print('!!!!!\n\n')
chameleon_competition='competition_as_chameleon'
non_chameleon_competition='competition_as_non_chameleon'
undercover_competition='competition_as_undercover'
non_undercover_competition='competition_as_non_undercover'
airport_competition='competition_airportfee'
prisoner_competition='competition_prisoner'
public_good_competition='competition_public_good'
result_dir = args.result_dir

save_dir=os.path.join(current_dir, result_dir)


def run(
    test_model='o1-preview-pgm',
    base_model='gpt-4'
):
     
    # if chatbox is not None:
    #     global_config.chatbox = chatbox
    
    test_player_model_name=test_model
    base_player_model_name=base_model

    fix_base_model=True
    path = save_dir + '/metrics.json'
    
    # if you want to test the pgm version, add the postfix"-pgm" after the name of the openai models.
    # test_player_model_name='gpt-3.5-turbo-pgm'
    
    num_of_game=1 << 5

    print('>>>>>>>>>>>>>>> We are running Chameleon game') 
    competition_chameleon = Competition_Chameleon()
    competition_chameleon.run(config_dir, non_chameleon_competition, save_dir+'/chameleon', test_player_model_name, base_player_model_name, fix_base_model=fix_base_model, num_of_game=num_of_game)
    
    print('>>>>>>>>>>>>>>> We are running Chameleon game')    
    competition_chameleon = Competition_Chameleon()
    competition_chameleon.run(config_dir, chameleon_competition, save_dir+'/chameleon', test_player_model_name, base_player_model_name,fix_base_model=fix_base_model, num_of_game=num_of_game)

    print('>>>>>>>>>>>>>>> We are running undercover game')
    competition_undercover = Competition_Under_Cover()
    competition_undercover.run(config_dir, undercover_competition, save_dir+'/undercover', test_player_model_name, base_player_model_name, fix_base_model=fix_base_model, num_of_game=num_of_game)

    print('>>>>>>>>>>>>>>> We are running undercover game')
    competition_chameleon = Competition_Under_Cover()
    competition_chameleon.run(config_dir, non_undercover_competition, save_dir+'/undercover', test_player_model_name, base_player_model_name, fix_base_model=fix_base_model, num_of_game=num_of_game)

    print('>>>>>>>>>>>>>>> We are running airport game')
    competition_airportfee = Competition_Airportfee()
    competition_airportfee.run(config_dir, airport_competition, save_dir+'/airportfee', test_player_model_name,base_player_model_name, fix_base_model=fix_base_model, num_of_game=num_of_game)

    print('>>>>>>>>>>>>>>> We are running Prisoner game')
    competition_pirportfee = Competition_Prisoner()
    competition_pirportfee.run(config_dir, prisoner_competition, save_dir+'/prisoner', test_player_model_name, base_player_model_name, num_of_game=num_of_game)


    print('>>>>>>>>>>>>>>> We are running pulic good game')
    competition_pirportfee = Competition_Public_Good()
    competition_pirportfee.run(config_dir, public_good_competition, save_dir+'/public_good', test_player_model_name, base_player_model_name, num_of_game=num_of_game)
    
    from metrics_release import Metric
    
    print('>>>>>>>>>>>>>>> Calculating the assessment results')
    Metric_cal = Metric(num_of_game=num_of_game)
    Metric_cal.metric_calculation(path, result_dir, test_player_model_name.split('/')[-1].split('@')[0], base_player_model_name.split('/')[-1].split('@')[0])


run(
    test_model = args.test_model,
    base_model = args.base_model
)