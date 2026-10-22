"""How a verified caller is described to the CRM agent (the JWT attributes). The factual caller line and the
defanging of caller text are generic and stay in core/people.py with the rest of the per-person isolation."""
from core.people import Person


def caller_attributes(person: Person) -> dict:
    """The caller as JWT attributes for the CRM agent (string -> string). Only what the integrator gave."""
    attrs = {"channel": "kaki", "contact_ref": person.id}
    for key, value in (("contact_id", person.customer_id), ("contact_email", person.email),
                       ("contact_phone", person.phone), ("contact_name", person.name)):
        if value:
            attrs[key] = value
    return attrs
