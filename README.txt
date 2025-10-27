STEPS -----

1.
Run the combine_jsons.py -> you will get a combined_papers.json file.

2.
Copy paste this combined_papers.json file to the model_1 folder (download this to your machine) which contains these python scripts.

3.
Run in this order -> 
-> open terminal -> run command - python generate_model.py 
-> then you should see a pickle file.
-> terminal -> run command - python predict_gui.py
-> click on the tkinter gui tool to upload the stress strain curve csv/xlsx you get from webplot digitizer -> upload -> get prediction of alloy composition.