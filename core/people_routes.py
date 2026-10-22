"""
HTTP API for the people Kaki talks to (core/people.py). Server-to-server: every route is local-only like
the settings routes (foreign Host / cross-origin writes are refused) AND needs the integrator's key
(X-Kaki-Integrator-Key = KAKI_INTEGRATOR_KEY), because these routes name or erase other people's data.

    POST   /api/people/resolve         {contact}                  -> {person_id}   (creates the person)
    POST   /api/people/notifications   {person_id | contact}      -> {notifications}  their due reminders, cleared on read
    POST   /api/people/forget          {person_id | contact}      -> erase everything Kaki holds about them
    DELETE /api/people/{person_id}                                -> the same, by id

The owner's data is never reachable here: ids are opaque hashes and "owner" is refused.
"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from core.engine import engine
from core.people import PersonError
from core.settings_routes import local_only

router = APIRouter(prefix="/api/people", dependencies=[Depends(local_only)])


class PersonRef(BaseModel):
    person_id: Optional[str] = Field(default=None, max_length=64)
    contact: Optional[dict] = None


def _gate(request: Request, ref: Optional[PersonRef] = None, create: bool = False):
    """-> Person. Raises HTTPException with the right status for any identity problem."""
    people = engine.people
    try:
        people.check_integrator(request.headers)
        if ref is None:
            return None
        person = people.resolve(person_id=ref.person_id, contact=ref.contact)
        if create:
            people.store.touch(person.id)
            people.clear_tombstone(person.id)
        return person
    except PersonError as e:
        raise HTTPException(status_code=e.status, detail=e.detail)


@router.post("/resolve")
def resolve(ref: PersonRef, request: Request):
    person = _gate(request, ref, create=True)
    return {"person_id": person.id}


@router.post("/notifications")
def notifications(ref: PersonRef, request: Request):
    person = _gate(request, ref)
    if not engine.people.store.exists(person.id):
        return {"notifications": []}
    try:
        return {"notifications": engine.people.scope(person).take_notifications()}
    except PersonError as e:
        raise HTTPException(status_code=e.status, detail=e.detail)


@router.post("/forget")
def forget(ref: PersonRef, request: Request):
    person = _gate(request, ref)
    try:
        return engine.people.forget(person.id)
    except PersonError as e:
        raise HTTPException(status_code=e.status, detail=e.detail)


@router.delete("/{person_id}")
def forget_by_id(person_id: str, request: Request):
    _gate(request)
    try:
        return engine.people.forget(person_id)
    except PersonError as e:
        raise HTTPException(status_code=e.status, detail=e.detail)
