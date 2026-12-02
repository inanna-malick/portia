-- Installing these keys after loading also validates Sakila's store/staff cycle.
ALTER TABLE "film" ADD CONSTRAINT fk_film_language FOREIGN KEY (language_id) REFERENCES language (language_id);
ALTER TABLE "film" ADD CONSTRAINT fk_film_language_original FOREIGN KEY (original_language_id) REFERENCES language (language_id);
ALTER TABLE "film_actor" ADD CONSTRAINT fk_film_actor_actor FOREIGN KEY (actor_id) REFERENCES actor (actor_id) ON DELETE NO ACTION ON UPDATE CASCADE;
ALTER TABLE "film_actor" ADD CONSTRAINT fk_film_actor_film FOREIGN KEY (film_id) REFERENCES film (film_id) ON DELETE NO ACTION ON UPDATE CASCADE;
ALTER TABLE "film_category" ADD CONSTRAINT fk_film_category_film FOREIGN KEY (film_id) REFERENCES film (film_id) ON DELETE NO ACTION ON UPDATE CASCADE;
ALTER TABLE "film_category" ADD CONSTRAINT fk_film_category_category FOREIGN KEY (category_id) REFERENCES category (category_id) ON DELETE NO ACTION ON UPDATE CASCADE;
ALTER TABLE "city" ADD CONSTRAINT fk_city_country FOREIGN KEY (country_id) REFERENCES country (country_id) ON DELETE NO ACTION ON UPDATE CASCADE;
ALTER TABLE "address" ADD CONSTRAINT fk_address_city FOREIGN KEY (city_id) REFERENCES city (city_id) ON DELETE NO ACTION ON UPDATE CASCADE;
ALTER TABLE "store" ADD CONSTRAINT fk_store_staff FOREIGN KEY (manager_staff_id) REFERENCES staff (staff_id);
ALTER TABLE "store" ADD CONSTRAINT fk_store_address FOREIGN KEY (address_id) REFERENCES address (address_id);
ALTER TABLE "staff" ADD CONSTRAINT fk_staff_store FOREIGN KEY (store_id) REFERENCES store (store_id) ON DELETE NO ACTION ON UPDATE CASCADE;
ALTER TABLE "staff" ADD CONSTRAINT fk_staff_address FOREIGN KEY (address_id) REFERENCES address (address_id) ON DELETE NO ACTION ON UPDATE CASCADE;
ALTER TABLE "customer" ADD CONSTRAINT fk_customer_store FOREIGN KEY (store_id) REFERENCES store (store_id) ON DELETE NO ACTION ON UPDATE CASCADE;
ALTER TABLE "customer" ADD CONSTRAINT fk_customer_address FOREIGN KEY (address_id) REFERENCES address (address_id) ON DELETE NO ACTION ON UPDATE CASCADE;
ALTER TABLE "inventory" ADD CONSTRAINT fk_inventory_store FOREIGN KEY (store_id) REFERENCES store (store_id) ON DELETE NO ACTION ON UPDATE CASCADE;
ALTER TABLE "inventory" ADD CONSTRAINT fk_inventory_film FOREIGN KEY (film_id) REFERENCES film (film_id) ON DELETE NO ACTION ON UPDATE CASCADE;
ALTER TABLE "rental" ADD CONSTRAINT fk_rental_staff FOREIGN KEY (staff_id) REFERENCES staff (staff_id);
ALTER TABLE "rental" ADD CONSTRAINT fk_rental_inventory FOREIGN KEY (inventory_id) REFERENCES inventory (inventory_id);
ALTER TABLE "rental" ADD CONSTRAINT fk_rental_customer FOREIGN KEY (customer_id) REFERENCES customer (customer_id);
ALTER TABLE "payment" ADD CONSTRAINT fk_payment_rental FOREIGN KEY (rental_id) REFERENCES rental (rental_id) ON DELETE SET NULL ON UPDATE CASCADE;
ALTER TABLE "payment" ADD CONSTRAINT fk_payment_customer FOREIGN KEY (customer_id) REFERENCES customer (customer_id);
ALTER TABLE "payment" ADD CONSTRAINT fk_payment_staff FOREIGN KEY (staff_id) REFERENCES staff (staff_id);

-- The recorded room origin and last committed action time travel with database
-- forks. ALTER SEQUENCE RESTART is transactional, including savepoint rollback.
-- It leaves the clock outside pg_stat_xact_user_tables' mutation accounting.
CREATE SCHEMA portia_nursery;
CREATE TABLE portia_nursery.clock_origin (utc_second bigint NOT NULL);
INSERT INTO portia_nursery.clock_origin VALUES (1767225600);
CREATE SEQUENCE portia_nursery.action_clock AS bigint MINVALUE 0 START WITH 0;

CREATE FUNCTION portia_nursery.advance_action_clock() RETURNS trigger LANGUAGE plpgsql AS $clock$
DECLARE
    action_second bigint;
BEGIN
    -- A physical FK cascade or internal last_update write inherits the same tick.
    IF pg_trigger_depth() = 1 THEN
        PERFORM pg_advisory_xact_lock('portia_nursery.action_clock'::regclass::oid::bigint);
        SELECT greatest(origin.utc_second, clock.last_value + 1) INTO STRICT action_second
        FROM portia_nursery.clock_origin origin CROSS JOIN portia_nursery.action_clock clock;
        EXECUTE format('ALTER SEQUENCE portia_nursery.action_clock RESTART WITH %s', action_second);
    END IF;
    RETURN NULL;
END;
$clock$;

-- Preserve the upstream AFTER timing: NOT NULL checks and RETURNING see the
-- caller's row. Stop the timestamp update when the logical clock is already
-- present, including for rows changed by a cascading foreign-key update.
CREATE FUNCTION sakila_touch_last_update() RETURNS trigger LANGUAGE plpgsql AS $fn$
DECLARE
    changed_at timestamp;
BEGIN
    SELECT to_timestamp(last_value) AT TIME ZONE 'UTC' INTO STRICT changed_at
    FROM portia_nursery.action_clock;
    IF NEW.last_update IS DISTINCT FROM changed_at THEN
        EXECUTE format('UPDATE ONLY %I.%I SET last_update = $1 WHERE ctid = $2',
                       TG_TABLE_SCHEMA, TG_TABLE_NAME)
            USING changed_at, NEW.ctid;
    END IF;
    RETURN NULL;
END;
$fn$;

-- Install the same pair of timestamp triggers after the historical rows load.
DO $triggers$
DECLARE
    relation text;
BEGIN
    FOREACH relation IN ARRAY ARRAY[
        'language', 'category', 'actor', 'film', 'film_actor', 'film_category',
        'country', 'city', 'address', 'store', 'staff', 'customer',
        'inventory', 'rental', 'payment'
    ] LOOP
        EXECUTE format(
            'CREATE TRIGGER clock_action BEFORE INSERT OR UPDATE OR DELETE ON %I FOR EACH STATEMENT EXECUTE FUNCTION portia_nursery.advance_action_clock()',
            relation
        );
        EXECUTE format(
            'CREATE TRIGGER %I AFTER INSERT ON %I FOR EACH ROW EXECUTE FUNCTION sakila_touch_last_update()',
            relation || '_trigger_ai', relation
        );
        EXECUTE format(
            'CREATE TRIGGER %I AFTER UPDATE ON %I FOR EACH ROW EXECUTE FUNCTION sakila_touch_last_update()',
            relation || '_trigger_au', relation
        );
    END LOOP;
END;
$triggers$;
