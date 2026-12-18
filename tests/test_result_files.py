"""Pickled result files name each class by the module it was defined in when they were written. Those classes now live
in lab/, so the old names must still lead to them, or the old results stop loading."""

import friends_retrain
import lab.friends
import lab.takes
import lab.training
import new_person
import train_letters


def test_old_module_names_still_lead_to_the_moved_classes() -> None:
    assert train_letters.Scores is lab.training.Scores
    assert new_person.TakeReading is lab.takes.TakeReading


def test_friends_retrain_run_as_a_script_still_finds_its_result_class() -> None:
    # Its results.pkl files the class under __main__, which is friends_retrain when it runs.
    assert friends_retrain.EverythingResult is lab.friends.EverythingResult
